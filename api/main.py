import os
import re
import sqlite3
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse


app = FastAPI(title="Vehicle Analytics API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

SQLITE_PATH = os.getenv("SQLITE_PATH", os.path.join(os.path.dirname(__file__), "vehicle_analytics.db"))
USE_POSTGRES = bool(os.getenv("PGHOST"))
SESSION_ID = str(uuid.uuid4())
DATABASE_ERROR = None


@contextmanager
def sqlite_connection():
    db = sqlite3.connect(SQLITE_PATH)
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def postgres_connection():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as error:
        raise HTTPException(status_code=503, detail="PostgreSQL driver is not installed") from error

    try:
        return psycopg.connect(
            host=os.getenv("PGHOST", "localhost"),
            port=int(os.getenv("PGPORT", "5432")),
            dbname=os.getenv("PGDATABASE", "vehicle_analytics"),
            user=os.getenv("PGUSER", "vehicle"),
            password=os.getenv("PGPASSWORD", "vehicle"),
            connect_timeout=3,
            row_factory=dict_row,
        )
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail=f"PostgreSQL unavailable: {error}") from error


def connection():
    return postgres_connection() if USE_POSTGRES else sqlite_connection()


def init_database():
    if USE_POSTGRES:
        with postgres_connection() as db:
            db.execute(
                "ALTER TABLE vehicle_events ADD COLUMN IF NOT EXISTS "
                "session_id TEXT NOT NULL DEFAULT 'legacy'"
            )
            db.execute("ALTER TABLE vehicle_events ADD COLUMN IF NOT EXISTS plate TEXT")
            db.execute("ALTER TABLE vehicle_events ADD COLUMN IF NOT EXISTS speed DOUBLE PRECISION")
            db.execute(
                "ALTER TABLE vehicle_events DROP CONSTRAINT IF EXISTS "
                "vehicle_events_source_id_vehicle_id_direction_key"
            )
            db.execute("DROP INDEX IF EXISTS vehicle_events_unique")
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS vehicle_events_unique "
                "ON vehicle_events (source_id, session_id, vehicle_id, direction)"
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_sightings (
                    id BIGSERIAL PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    vehicle_id INTEGER NOT NULL,
                    vehicle_type TEXT NOT NULL DEFAULT 'vehicle',
                    color TEXT NOT NULL,
                    plate TEXT,
                    speed DOUBLE PRECISION,
                    first_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    source_id TEXT NOT NULL DEFAULT 'traffic',
                    UNIQUE (source_id, session_id, vehicle_id)
                )
                """
            )
            db.execute(
                "ALTER TABLE vehicle_sightings ADD COLUMN IF NOT EXISTS "
                "vehicle_type TEXT NOT NULL DEFAULT 'vehicle'"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS vehicle_sightings_source_seen_idx "
                "ON vehicle_sightings (source_id, last_seen DESC)"
            )
        return

    with sqlite_connection() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS vehicle_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL DEFAULT 'legacy',
                vehicle_id INTEGER NOT NULL,
                color TEXT NOT NULL,
                plate TEXT,
                speed REAL,
                timestamp TEXT NOT NULL,
                direction TEXT NOT NULL CHECK (direction IN ('in', 'out')),
                source_id TEXT NOT NULL DEFAULT 'traffic'
            )
            """
        )
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(vehicle_events)").fetchall()
        }
        if "session_id" not in columns:
            db.execute(
                "ALTER TABLE vehicle_events ADD COLUMN session_id TEXT NOT NULL DEFAULT 'legacy'"
            )
        if "plate" not in columns:
            db.execute("ALTER TABLE vehicle_events ADD COLUMN plate TEXT")
        if "speed" not in columns:
            db.execute("ALTER TABLE vehicle_events ADD COLUMN speed REAL")
        db.execute("DROP INDEX IF EXISTS vehicle_events_unique")
        db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS vehicle_events_unique "
            "ON vehicle_events (source_id, session_id, vehicle_id, direction)"
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS vehicle_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                vehicle_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL DEFAULT 'vehicle',
                color TEXT NOT NULL,
                plate TEXT,
                speed REAL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                source_id TEXT NOT NULL DEFAULT 'traffic',
                UNIQUE (source_id, session_id, vehicle_id)
            )
            """
        )
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(vehicle_sightings)").fetchall()
        }
        if "vehicle_type" not in columns:
            db.execute(
                "ALTER TABLE vehicle_sightings ADD COLUMN "
                "vehicle_type TEXT NOT NULL DEFAULT 'vehicle'"
            )
        db.execute(
            "CREATE INDEX IF NOT EXISTS vehicle_sightings_source_seen_idx "
            "ON vehicle_sightings (source_id, last_seen DESC)"
        )
init_database()


class CameraDetector:
    VEHICLE_CLASSES = {1, 2, 3, 5, 7}
    VEHICLE_NAMES = {
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }
    LINE_RATIO = 0.55
    TRACK_TIMEOUT = 2.0
    TRACK_CONFIRMATION_HITS = 3
    OCR_INTERVAL = 3.0
    DETECTION_CONFIDENCE = 0.35

    def __init__(self):
        model_path = os.getenv(
            "YOLO_MODEL",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "yolov8n.onnx")),
        )
        self.frame = None
        self.frame_version = 0
        self.frame_lock = threading.Lock()
        self.frame_available = threading.Event()
        self.running = False
        self.camera_open = False
        self.error = None
        self.frame_warning = None
        self.session = None
        self.session_id = SESSION_ID
        self.input_name = None
        self.output_name = None
        self.trackers = {}
        self.counted = set()
        self.next_track_id = 1
        self.frame_count = 0
        self.latest_detections = []
        self.last_ocr_at = 0.0
        self.capture_fps = 0.0
        self.inference_fps = 0.0
        self.capture_width = 0
        self.capture_height = 0
        self.camera_source = os.getenv(
            "CAMERA_SOURCE",
            os.getenv("CAMERA_RTSP_URL", os.getenv("INPUT_RTSP_URL", "0")),
        )
        self.latest_detection_count = 0
        self.last_capture_at = time.monotonic()
        self.last_inference_at = time.monotonic()
        self.plate_country = os.getenv("PLATE_COUNTRY", "IN").upper()
        self.ocr = None
        self.ocr_error = None
        try:
            from rapidocr_onnxruntime import RapidOCR

            self.ocr = RapidOCR()
        except Exception as error:
            self.ocr_error = f"Unable to load plate OCR: {error}"

        if os.path.exists(model_path):
            try:
                options = ort.SessionOptions()
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.intra_op_num_threads = max(1, int(os.getenv("YOLO_INTRA_OP_THREADS", "1")))
                options.inter_op_num_threads = 1
                cv2.setNumThreads(1)
                providers = ort.get_available_providers()
                execution_providers = (
                    ["DmlExecutionProvider", "CPUExecutionProvider"]
                    if "DmlExecutionProvider" in providers
                    else ["CPUExecutionProvider"]
                )
                self.session = ort.InferenceSession(
                    model_path,
                    sess_options=options,
                    providers=execution_providers,
                )
                self.input_name = self.session.get_inputs()[0].name
                self.output_name = self.session.get_outputs()[0].name
            except Exception as error:
                self.error = f"Unable to load ONNX model: {error}"
        else:
            self.error = f"ONNX model not found: {model_path}"

        self.thread = threading.Thread(target=self.run, daemon=True, name="camera-detector")
        self.thread.start()

    def run(self):
        if self.session is None:
            return

        self.running = True
        self.execution_provider = self.session.get_providers()[0]
        workers = (
            threading.Thread(
                target=self.inference_loop,
                daemon=True,
                name="vehicle-inference",
            ),
            threading.Thread(
                target=self.render_loop,
                daemon=True,
                name="camera-stream-encoder",
            ),
        )
        for worker in workers:
            worker.start()

        while self.running:
            source = self.camera_source
            if source.isdigit():
                source = int(source)
            camera = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
            self.camera_open = camera.isOpened()
            if not self.camera_open:
                self.error = f"Unable to open camera source: {self.camera_source}"
                camera.release()
                time.sleep(2)
                continue

            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if isinstance(source, int):
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            self.capture_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.capture_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.error = None
            fps_started = time.monotonic()
            fps_frames = 0

            while self.running:
                ok, frame = camera.read()
                if not ok:
                    self.error = "Camera frame read failed; reconnecting"
                    break

                self.frame_count += 1
                now = time.monotonic()
                fps_frames += 1
                if now - fps_started >= 1:
                    self.capture_fps = fps_frames / (now - fps_started)
                    fps_started = now
                    fps_frames = 0

                with self.frame_lock:
                    self.latest_frame = frame
                    self.latest_frame_version = self.frame_count
                self.frame_available.set()

            camera.release()
            self.camera_open = False
            if self.running:
                time.sleep(1)

    def render_loop(self):
        last_version = -1
        last_publish = 0.0

        while self.running:
            now = time.monotonic()
            if now - last_publish < 1 / 20:
                time.sleep(0.002)
                continue

            with self.frame_lock:
                frame = getattr(self, "latest_frame", None)
                version = getattr(self, "latest_frame_version", -1)
                detections = self.latest_detections
                if frame is not None and version != last_version:
                    frame = frame.copy()

            if frame is None or version == last_version:
                time.sleep(0.005)
                continue

            annotated = self.annotate(frame, detections)
            height, width = annotated.shape[:2]
            if width > 960:
                annotated = cv2.resize(
                    annotated,
                    (960, int(height * 960 / width)),
                    interpolation=cv2.INTER_AREA,
                )
            _, encoded = cv2.imencode(
                ".jpg",
                annotated,
                [cv2.IMWRITE_JPEG_QUALITY, 68],
            )
            if encoded is not None:
                with self.frame_lock:
                    self.frame = encoded.tobytes()
                    self.frame_version += 1
                last_version = version
                last_publish = now

    def inference_loop(self):
        last_version = -1
        fps_started = time.monotonic()
        fps_runs = 0

        while self.running:
            if not self.frame_available.wait(timeout=0.25):
                continue
            with self.frame_lock:
                frame = getattr(self, "latest_frame", None)
                version = getattr(self, "latest_frame_version", -1)
                if frame is not None and version != last_version:
                    frame = frame.copy()
            if frame is None or version == last_version:
                self.frame_available.clear()
                continue

            last_version = version
            self.frame_warning = self.frame_quality_warning(frame)
            if self.frame_warning:
                detections = []
                self.update_tracks(detections, frame)
            else:
                detections = self.detect(frame)
                detections = self.update_tracks(detections, frame)
            with self.frame_lock:
                self.latest_detections = detections
                self.latest_detection_count = len(detections)

            fps_runs += 1
            now = time.monotonic()
            if now - fps_started >= 1:
                self.inference_fps = fps_runs / (now - fps_started)
                fps_started = now
                fps_runs = 0

    @staticmethod
    def frame_quality_warning(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sample = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA)
        if float(np.mean(sample)) < 18 and float(np.percentile(sample, 90)) < 32:
            return "Camera image is too dark. Detection and counting are paused; aim the camera at traffic and check lighting/exposure."
        return None

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(640 / width, 640 / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height))
        pad_x = (640 - resized_width) // 2
        pad_y = (640 - resized_height) // 2
        resized = cv2.copyMakeBorder(
            resized,
            pad_y,
            640 - resized_height - pad_y,
            pad_x,
            640 - resized_width - pad_x,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        try:
            output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        except Exception as error:
            self.error = str(error)
            return []

        if output.ndim == 3:
            output = output[0]
        if output.shape[0] == 84:
            output = output.transpose(1, 0)

        candidates = []
        if output.shape[1] < 6:
            return candidates

        class_scores = output[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)
        candidate_indices = np.flatnonzero(
            np.isin(class_ids, tuple(self.VEHICLE_CLASSES))
            & (confidences >= self.DETECTION_CONFIDENCE)
        )

        for index in candidate_indices:
            row = output[index]
            cx, cy, box_width, box_height = row[:4]
            class_id = int(class_ids[index])
            confidence = float(confidences[index])
            x1 = int(((cx - box_width / 2) - pad_x) / scale)
            y1 = int(((cy - box_height / 2) - pad_y) / scale)
            x2 = int(((cx + box_width / 2) - pad_x) / scale)
            y2 = int(((cy + box_height / 2) - pad_y) / scale)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 > x1 and y2 > y1:
                candidates.append((x1, y1, x2, y2, confidence, class_id))

        if not candidates:
            return []
        boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2, _, _ in candidates]
        confidences = [item[4] for item in candidates]
        indexes = cv2.dnn.NMSBoxes(
            boxes, confidences, self.DETECTION_CONFIDENCE, 0.45
        )
        if len(indexes) == 0:
            return []
        return [candidates[int(index)] for index in indexes.flatten()]

    def update_tracks(self, detections, frame):
        height, width = frame.shape[:2]
        line_y = int(height * self.LINE_RATIO)
        now = time.monotonic()
        matched_tracks = set()
        tracked = []

        for x1, y1, x2, y2, confidence, class_id in sorted(
            detections, key=lambda detection: detection[4], reverse=True
        ):
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            track_id = None
            best_score = -1

            for existing_id, candidate in self.trackers.items():
                elapsed = now - candidate["last_seen"]
                if (
                    existing_id in matched_tracks
                    or elapsed > self.TRACK_TIMEOUT
                    or candidate["class_id"] != class_id
                ):
                    continue
                previous_x, previous_y = candidate["position"]
                velocity_x, velocity_y = candidate["velocity"]
                prediction_time = min(elapsed, 0.75)
                predicted_x = previous_x + velocity_x * prediction_time
                predicted_y = previous_y + velocity_y * prediction_time
                distance = ((center_x - predicted_x) ** 2 + (center_y - predicted_y) ** 2) ** 0.5
                track_width = candidate["box"][2] - candidate["box"][0]
                track_height = candidate["box"][3] - candidate["box"][1]
                detection_width = x2 - x1
                detection_height = y2 - y1
                max_distance = max(
                    75,
                    1.2 * (track_width**2 + track_height**2) ** 0.5,
                    (velocity_x**2 + velocity_y**2) ** 0.5 * prediction_time * 1.5,
                )
                predicted_box = (
                    candidate["box"][0] + predicted_x - previous_x,
                    candidate["box"][1] + predicted_y - previous_y,
                    candidate["box"][2] + predicted_x - previous_x,
                    candidate["box"][3] + predicted_y - previous_y,
                )
                overlap = self.box_iou(predicted_box, (x1, y1, x2, y2))
                size_ratio = min(
                    detection_width * detection_height,
                    track_width * track_height,
                ) / max(
                    detection_width * detection_height,
                    track_width * track_height,
                    1,
                )
                if size_ratio < 0.2 or (overlap < 0.05 and distance > max_distance):
                    continue
                score = overlap + 0.2 * max(0, 1 - distance / max_distance)
                if score > best_score:
                    best_score = score
                    track_id = existing_id

            if track_id is None:
                track_id = self.next_track_id
                self.next_track_id += 1

            matched_tracks.add(track_id)
            track = self.trackers.get(track_id)
            color = self.classify_color(frame, (x1, y1, x2, y2))
            previous_y = None
            if track is None:
                track = {
                    "position": (center_x, center_y),
                    "box": (x1, y1, x2, y2),
                    "class_id": class_id,
                    "vehicle_type": self.VEHICLE_NAMES[class_id],
                    "velocity": (0.0, 0.0),
                    "last_seen": now,
                    "speed": 0.0,
                    "color": color,
                    "plate": None,
                    "last_ocr": 0.0,
                    "last_persisted_at": 0.0,
                    "hits": 1,
                    "persisted": False,
                    "pending_crossings": set(),
                }
                self.trackers[track_id] = track
            else:
                previous_x, previous_y = track["position"]
                elapsed = max(now - track["last_seen"], 0.001)
                track["hits"] += 1
                velocity_x = (center_x - previous_x) / elapsed
                velocity_y = (center_y - previous_y) / elapsed
                track["velocity"] = (
                    0.6 * track["velocity"][0] + 0.4 * velocity_x,
                    0.6 * track["velocity"][1] + 0.4 * velocity_y,
                )
                instant_speed = (velocity_x**2 + velocity_y**2) ** 0.5
                track["speed"] = 0.65 * track["speed"] + 0.35 * instant_speed
                track["position"] = (center_x, center_y)
                track["box"] = (x1, y1, x2, y2)
                track["class_id"] = class_id
                track["vehicle_type"] = self.VEHICLE_NAMES[class_id]
                track["last_seen"] = now
                track["color"] = color

            if previous_y is not None:
                if previous_y < line_y <= center_y:
                    track["pending_crossings"].add("out")
                elif previous_y >= line_y > center_y:
                    track["pending_crossings"].add("in")

            if track["hits"] >= self.TRACK_CONFIRMATION_HITS and not track["persisted"]:
                track["persisted"] = record_vehicle_sighting(
                    self.session_id,
                    track_id,
                    track["vehicle_type"],
                    track["color"],
                    track["plate"],
                    track["speed"],
                    "traffic",
                )
                if track["persisted"]:
                    track["last_persisted_at"] = now
            elif track["persisted"] and now - track["last_persisted_at"] >= 2:
                update_vehicle_sighting(
                    self.session_id,
                    track_id,
                    track["vehicle_type"],
                    track["color"],
                    track["plate"],
                    track["speed"],
                    "traffic",
                )
                track["last_persisted_at"] = now

            if (
                track["persisted"]
                and self.ocr
                and not track["plate"]
                and now - track["last_ocr"] >= self.OCR_INTERVAL
                and now - self.last_ocr_at >= self.OCR_INTERVAL
            ):
                track["last_ocr"] = now
                self.last_ocr_at = now
                track["plate"] = self.read_plate(frame[y1:y2, x1:x2])
                if track["plate"]:
                    update_vehicle_sighting(
                        self.session_id,
                        track_id,
                        track["vehicle_type"],
                        track["color"],
                        track["plate"],
                        track["speed"],
                        "traffic",
                    )

            for direction in tuple(track["pending_crossings"]):
                key = (track_id, direction)
                if key in self.counted:
                    track["pending_crossings"].discard(direction)
                elif track["persisted"]:
                    self.counted.add(key)
                    update_vehicle_sighting(
                        self.session_id,
                        track_id,
                        track["vehicle_type"],
                        track["color"],
                        track["plate"],
                        track["speed"],
                        "traffic",
                    )
                    insert_camera_event(
                        self.session_id,
                        track_id,
                        track["color"],
                        key[1],
                        track["plate"],
                        track["speed"],
                    )
                    track["pending_crossings"].discard(direction)
            if track["hits"] >= self.TRACK_CONFIRMATION_HITS:
                tracked.append(
                    (
                        track_id, x1, y1, x2, y2, confidence, class_id,
                        track["color"], track["plate"], track["speed"],
                    )
                )

        for stale_id in list(self.trackers):
            if now - self.trackers[stale_id]["last_seen"] > self.TRACK_TIMEOUT:
                del self.trackers[stale_id]
                self.counted = {item for item in self.counted if item[0] != stale_id}
        return tracked

    @staticmethod
    def box_iou(first, second):
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        return intersection / max(first_area + second_area - intersection, 1)

    @staticmethod
    def classify_color(frame, box):
        x1, y1, x2, y2 = box
        box_width, box_height = x2 - x1, y2 - y1
        left = x1 + int(box_width * 0.15)
        right = x2 - int(box_width * 0.15)
        top = y1 + int(box_height * 0.35)
        bottom = y2 - int(box_height * 0.1)
        roi = frame[max(0, top):max(0, bottom), max(0, left):max(0, right)]
        if roi.size == 0:
            return "unknown"

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        saturated = hsv[hsv[:, 1] >= 55]
        if len(saturated) >= 10:
            categories = []
            for hue, _, value in saturated:
                if hue < 10 or hue >= 170:
                    categories.append("red")
                elif hue < 20:
                    categories.append("brown" if value < 150 else "orange")
                elif hue < 35:
                    categories.append("yellow")
                elif hue < 85:
                    categories.append("green")
                elif hue < 135:
                    categories.append("blue")
                else:
                    categories.append("purple")
            return Counter(categories).most_common(1)[0][0]

        median_value = float(np.median(hsv[:, 2]))
        if median_value < 55:
            return "black"
        if median_value < 115:
            return "gray"
        if median_value < 190:
            return "silver"
        return "white"

    def read_plate(self, vehicle_crop):
        if vehicle_crop.size == 0:
            return None
        try:
            result, _ = self.ocr(vehicle_crop)
        except Exception as error:
            self.ocr_error = f"Plate OCR failed: {error}"
            self.ocr = None
            return None
        if not result:
            return None

        for _, text, confidence in sorted(result, key=lambda item: float(item[2]), reverse=True):
            plate = re.sub(r"[^A-Z0-9]", "", text.upper())
            if float(confidence) < 0.35:
                continue
            if self.plate_country == "IN":
                valid = re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}", plate)
            else:
                valid = re.fullmatch(r"(?=.*[A-Z])(?=.*\d)[A-Z0-9]{5,12}", plate)
            if valid:
                return plate
        return None

    @staticmethod
    def annotate(frame, detections):
        height, width = frame.shape[:2]
        line_y = int(height * CameraDetector.LINE_RATIO)
        cv2.line(frame, (0, line_y), (width, line_y), (0, 220, 255), 2)

        for track_id, x1, y1, x2, y2, confidence, class_id, color, plate, speed in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 140), 2)
            label = (
                f"ID {track_id} {CameraDetector.VEHICLE_NAMES.get(class_id, 'vehicle')} "
                f"{confidence:.0%} {color}"
            )
            if plate:
                label += f" {plate}"
            label += f" {speed:.0f}px/s"
            cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 140), 2)
        return frame


def record_vehicle_sighting(session_id, vehicle_id, vehicle_type, color, plate, speed, source_id):
    global DATABASE_ERROR
    timestamp = datetime.now(timezone.utc)
    try:
        with connection() as db:
            if USE_POSTGRES:
                db.execute(
                    """
                    INSERT INTO vehicle_sightings
                        (session_id, vehicle_id, vehicle_type, color, plate, speed, first_seen, last_seen, source_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id, session_id, vehicle_id) DO NOTHING
                    """,
                    (
                        session_id, vehicle_id, vehicle_type, color, plate, speed,
                        timestamp, timestamp, source_id,
                    ),
                )
            else:
                db.execute(
                    """
                    INSERT OR IGNORE INTO vehicle_sightings
                        (session_id, vehicle_id, vehicle_type, color, plate, speed, first_seen, last_seen, source_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id, vehicle_id, vehicle_type, color, plate, speed,
                        timestamp.isoformat(), timestamp.isoformat(), source_id,
                    ),
                )
        DATABASE_ERROR = None
        return True
    except Exception as error:
        DATABASE_ERROR = f"Could not save vehicle sighting: {error}"
        print(DATABASE_ERROR, flush=True)
        return False


def update_vehicle_sighting(session_id, vehicle_id, vehicle_type, color, plate, speed, source_id):
    global DATABASE_ERROR
    timestamp = datetime.now(timezone.utc)
    try:
        with connection() as db:
            if USE_POSTGRES:
                db.execute(
                    """
                    INSERT INTO vehicle_sightings
                        (session_id, vehicle_id, vehicle_type, color, plate, speed, first_seen, last_seen, source_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id, session_id, vehicle_id) DO UPDATE
                    SET vehicle_type = EXCLUDED.vehicle_type,
                        color = EXCLUDED.color,
                        plate = COALESCE(EXCLUDED.plate, vehicle_sightings.plate),
                        speed = EXCLUDED.speed,
                        last_seen = EXCLUDED.last_seen
                    """,
                    (
                        session_id, vehicle_id, vehicle_type, color, plate, speed,
                        timestamp, timestamp, source_id,
                    ),
                )
            else:
                db.execute(
                    """
                    INSERT INTO vehicle_sightings
                        (session_id, vehicle_id, vehicle_type, color, plate, speed, first_seen, last_seen, source_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (source_id, session_id, vehicle_id) DO UPDATE
                    SET vehicle_type = excluded.vehicle_type,
                        color = excluded.color,
                        plate = COALESCE(excluded.plate, vehicle_sightings.plate),
                        speed = excluded.speed,
                        last_seen = excluded.last_seen
                    """,
                    (
                        session_id, vehicle_id, vehicle_type, color, plate, speed,
                        timestamp.isoformat(), timestamp.isoformat(), source_id,
                    ),
                )
        DATABASE_ERROR = None
    except Exception as error:
        DATABASE_ERROR = f"Could not update vehicle sighting: {error}"
        print(DATABASE_ERROR, flush=True)


def insert_camera_event(session_id, vehicle_id, color, direction, plate, speed):
    global DATABASE_ERROR
    timestamp = datetime.now(timezone.utc)
    try:
        with connection() as db:
            if USE_POSTGRES:
                db.execute(
                    """
                    INSERT INTO vehicle_events
                        (session_id, vehicle_id, color, plate, speed, timestamp, direction, source_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id, session_id, vehicle_id, direction) DO NOTHING
                    """,
                    (session_id, vehicle_id, color, plate, speed, timestamp, direction, "traffic"),
                )
            else:
                db.execute(
                    """
                    INSERT OR IGNORE INTO vehicle_events
                        (session_id, vehicle_id, color, plate, speed, timestamp, direction, source_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id, vehicle_id, color, plate, speed,
                        timestamp.isoformat(), direction, "traffic",
                    ),
                )
        DATABASE_ERROR = None
    except Exception as error:
        DATABASE_ERROR = f"Camera event write failed: {error}"
        print(DATABASE_ERROR, flush=True)


camera_detector = CameraDetector()


class VehicleEventCreate(BaseModel):
    vehicle_id: int = Field(gt=0)
    color: str = Field(min_length=1, max_length=64)
    plate: Optional[str] = Field(default=None, max_length=16)
    speed: Optional[float] = Field(default=None, ge=0)
    direction: str = Field(pattern="^(in|out)$")
    source_id: str = Field(default="traffic", min_length=1, max_length=128)
    timestamp: Optional[datetime] = None


@app.get("/")
def root():
    return {
        "service": "Vehicle Analytics API",
        "status": "ok",
        "health": "/health",
        "documentation": "/docs",
        "analytics": "/api/analytics?source_id=traffic",
        "vehicles": "/api/vehicles?source_id=traffic&limit=100",
        "events": "/api/events?source_id=traffic&limit=100",
    }


@app.get("/health")
def health():
    try:
        with connection() as db:
            db.execute("SELECT 1").fetchone()
        return {
            "status": "ok",
            "database": "PostgreSQL" if USE_POSTGRES else "SQLite",
        }
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {error}") from error


@app.get("/api/camera/status")
def camera_status():
    return {
        "running": camera_detector.running,
        "camera_open": camera_detector.camera_open,
        "model_loaded": camera_detector.session is not None,
        "error": camera_detector.error,
        "frame_warning": camera_detector.frame_warning,
        "capture_fps": round(camera_detector.capture_fps, 1),
        "inference_fps": round(camera_detector.inference_fps, 1),
        "resolution": f"{camera_detector.capture_width}x{camera_detector.capture_height}",
        "execution_provider": getattr(camera_detector, "execution_provider", "unknown"),
        "plate_ocr_ready": camera_detector.ocr is not None,
        "plate_ocr_error": camera_detector.ocr_error,
        "plate_country": camera_detector.plate_country,
        "speed_unit": "px/s",
        "source": camera_detector.camera_source,
        "detection_count": camera_detector.latest_detection_count,
        "database_error": DATABASE_ERROR,
        "database_backend": "PostgreSQL" if USE_POSTGRES else "SQLite",
    }


def camera_frames():
    last_version = -1
    while camera_detector.running:
        with camera_detector.frame_lock:
            frame = camera_detector.frame
            version = camera_detector.frame_version
        if frame is None or version == last_version:
            time.sleep(0.005)
            continue
        last_version = version
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame
            + b"\r\n"
        )


@app.get("/api/camera/feed")
def camera_feed():
    return StreamingResponse(
        camera_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/events")
def events(
    limit: int = Query(default=100, ge=1, le=1000),
    source_id: Optional[str] = None,
):
    placeholder = "%s" if USE_POSTGRES else "?"
    if source_id:
        query = (
            "SELECT id, vehicle_id, color, plate, speed, timestamp, direction, source_id "
            "FROM vehicle_events WHERE source_id = "
            + placeholder
            + " ORDER BY timestamp DESC LIMIT "
            + placeholder
        )
        params = (source_id, limit)
    else:
        query = (
            "SELECT id, vehicle_id, color, plate, speed, timestamp, direction, source_id "
            "FROM vehicle_events ORDER BY timestamp DESC LIMIT "
            + placeholder
        )
        params = (limit,)

    with connection() as db:
        rows = db.execute(query, params).fetchall()

    if USE_POSTGRES:
        return {"events": [dict(row) for row in rows]}
    return {"events": [dict(row) for row in rows]}


@app.get("/api/vehicles")
def vehicles(
    limit: int = Query(default=100, ge=1, le=1000),
    source_id: Optional[str] = None,
):
    placeholder = "%s" if USE_POSTGRES else "?"
    query = (
        "SELECT id, vehicle_id, vehicle_type, color, plate, speed, first_seen, last_seen, source_id "
        "FROM vehicle_sightings"
    )
    params = []
    if source_id:
        query += f" WHERE source_id = {placeholder}"
        params.append(source_id)
    query += f" ORDER BY last_seen DESC LIMIT {placeholder}"
    params.append(limit)

    with connection() as db:
        rows = db.execute(query, tuple(params)).fetchall()
    return {"vehicles": [dict(row) for row in rows]}


@app.post("/api/events", status_code=status.HTTP_201_CREATED)
def create_event(event: VehicleEventCreate):
    timestamp = event.timestamp or datetime.now(timezone.utc)

    try:
        with connection() as db:
            if USE_POSTGRES:
                row = db.execute(
                    """
                    INSERT INTO vehicle_events
                        (session_id, vehicle_id, color, plate, speed, timestamp, direction, source_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id, session_id, vehicle_id, direction)
                    DO NOTHING
                    RETURNING id, vehicle_id, color, plate, speed, timestamp, direction, source_id
                    """,
                    (
                        SESSION_ID,
                        event.vehicle_id,
                        event.color.strip(),
                        event.plate,
                        event.speed,
                        timestamp,
                        event.direction,
                        event.source_id,
                    ),
                ).fetchone()
            else:
                db.execute(
                    """
                    INSERT OR IGNORE INTO vehicle_events
                        (session_id, vehicle_id, color, plate, speed, timestamp, direction, source_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        SESSION_ID,
                        event.vehicle_id,
                        event.color.strip(),
                        event.plate,
                        event.speed,
                        timestamp.isoformat(),
                        event.direction,
                        event.source_id,
                    ),
                )
                row = db.execute(
                    """
                    SELECT id, vehicle_id, color, plate, speed, timestamp, direction, source_id
                    FROM vehicle_events
                    WHERE source_id = ? AND session_id = ? AND vehicle_id = ? AND direction = ?
                    """,
                    (event.source_id, SESSION_ID, event.vehicle_id, event.direction),
                ).fetchone()
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Could not persist vehicle event: {error}") from error

    if USE_POSTGRES:
        if row is None:
            with connection() as db:
                row = db.execute(
                    """
                    SELECT id, vehicle_id, color, plate, speed, timestamp, direction, source_id
                    FROM vehicle_events
                    WHERE source_id = %s AND session_id = %s AND vehicle_id = %s AND direction = %s
                    """,
                    (event.source_id, SESSION_ID, event.vehicle_id, event.direction),
                ).fetchone()
        return {"event": dict(row)}
    return {"event": dict(row)}


@app.get("/api/analytics")
def analytics(
    source_id: str = "traffic",
    from_timestamp: Optional[datetime] = Query(default=None, alias="from"),
    to_timestamp: Optional[datetime] = Query(default=None, alias="to"),
):
    placeholder = "%s" if USE_POSTGRES else "?"
    sighting_clauses = [f"source_id = {placeholder}"]
    sighting_params = [source_id]
    event_clauses = [f"source_id = {placeholder}"]
    event_params = [source_id]

    if from_timestamp:
        sighting_clauses.append(f"first_seen >= {placeholder}")
        sighting_params.append(from_timestamp.isoformat())
        event_clauses.append(f"timestamp >= {placeholder}")
        event_params.append(from_timestamp.isoformat())
    if to_timestamp:
        sighting_clauses.append(f"first_seen <= {placeholder}")
        sighting_params.append(to_timestamp.isoformat())
        event_clauses.append(f"timestamp <= {placeholder}")
        event_params.append(to_timestamp.isoformat())
    sighting_where = " AND ".join(sighting_clauses)
    event_where = " AND ".join(event_clauses)

    with connection() as db:
        total = db.execute(
            f"""
            SELECT COUNT(*) AS total
            FROM vehicle_sightings
            WHERE {sighting_where}
            """,
            tuple(sighting_params),
        ).fetchone()["total"]
        incoming = db.execute(
            f"""
            SELECT COUNT(*) AS count FROM vehicle_events
            WHERE {event_where} AND direction = 'in'
            """,
            tuple(event_params),
        ).fetchone()["count"]
        outgoing = db.execute(
            f"""
            SELECT COUNT(*) AS count FROM vehicle_events
            WHERE {event_where} AND direction = 'out'
            """,
            tuple(event_params),
        ).fetchone()["count"]
        colors = db.execute(
            f"""
            SELECT lower(color) AS color, COUNT(*) AS count
            FROM vehicle_sightings
            WHERE {sighting_where}
            GROUP BY lower(color)
            ORDER BY count DESC
            """,
            tuple(sighting_params),
        ).fetchall()
        types = db.execute(
            f"""
            SELECT lower(vehicle_type) AS vehicle_type, COUNT(*) AS count
            FROM vehicle_sightings
            WHERE {sighting_where}
            GROUP BY lower(vehicle_type)
            ORDER BY count DESC
            """,
            tuple(sighting_params),
        ).fetchall()

    return {
        "summary": {
            "total": total,
            "incoming": incoming,
            "outgoing": outgoing,
        },
        "colors": [dict(row) for row in colors],
        "types": [dict(row) for row in types],
    }
