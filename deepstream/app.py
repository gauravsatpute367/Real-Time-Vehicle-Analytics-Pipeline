#!/usr/bin/env python3
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

import psycopg
import pyds


def env_float(name, default):
    return float(os.getenv(name, str(default)))


def get_boolean_side(x, y, ax, ay, bx, by):
    return (bx - ax) * (y - ay) - (by - ay) * (x - ax)


class EventWriter:
    def __init__(self):
        self.queue = queue.Queue(maxsize=5000)
        self.source_id = os.getenv("SOURCE_ID", "traffic")
        self.running = True
        self.thread = threading.Thread(target=self._run, name="postgres-event-writer", daemon=True)
        self.thread.start()

    def add(self, vehicle_id, color, direction):
        try:
            self.queue.put_nowait((vehicle_id, color, direction, datetime.now(timezone.utc)))
        except queue.Full:
            print("Event queue full; dropping crossing", flush=True)

    def _run(self):
        while self.running:
            try:
                vehicle_id, color, direction, timestamp = self.queue.get(timeout=1)
                with psycopg.connect(
                    host=os.getenv("PGHOST", "localhost"),
                    port=int(os.getenv("PGPORT", "5432")),
                    dbname=os.getenv("PGDATABASE", "vehicle_analytics"),
                    user=os.getenv("PGUSER", "vehicle"),
                    password=os.getenv("PGPASSWORD", "vehicle"),
                    connect_timeout=5,
                ) as connection:
                    connection.execute(
                        """
                        INSERT INTO vehicle_events
                            (vehicle_id, color, timestamp, direction, source_id)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (source_id, vehicle_id, direction) DO NOTHING
                        """,
                        (vehicle_id, color, timestamp, direction, self.source_id),
                    )
            except queue.Empty:
                continue
            except psycopg.Error as error:
                print(f"PostgreSQL write failed: {error}", flush=True)
                time.sleep(1)

    def stop(self):
        self.running = False
        self.thread.join(timeout=3)


class Pipeline:
    def __init__(self):
        Gst.init(None)
        self.previous_sides = {}
        self.counted_ids = set()
        self.event_writer = EventWriter()
        self.ax = env_float("LINE_X1", 0.1)
        self.ay = env_float("LINE_Y1", 0.6)
        self.bx = env_float("LINE_X2", 0.9)
        self.by = env_float("LINE_Y2", 0.6)

    def tile_jelement(self, name):
        element = Gst.ElementFactory.make(name, name)
        if not element:
            raise RuntimeError(f"Unable to create GStreamer element: {name}")
        return element

    def build(self):
        source_url = os.getenv("INPUT_RTSP_URL", "rtsp://localhost:8554/traffic")
        pipeline = Gst.Pipeline.new("vehicle-analytics")

        source = self.tile_jelement("uridecodebin")
        streammux = self.tile_jelement("nvstreammux")
        streammux.set_property("batch-size", 1)
        streammux.set_property("width", 1920)
        streammux.set_property("height", 1080)
        streammux.set_property("batched-push-timeout", 40000)

        pgie = self.tile_jelement("nvinfer")
        pgie.set_property("config-file-path", "/opt/vehicle-analytics/deepstream/config_primary.txt")

        tracker = self.tile_jelement("nvtracker")
        tracker.set_property("ll-lib-file", "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so")
        tracker.set_property("tracker-width", 640)
        tracker.set_property("tracker-height", 384)
        tracker.set_property("display-tracking-id", 1)

        color_engine = "/opt/vehicle-analytics/models/vehicle-color.engine"
        sgie = None
        if os.path.exists(color_engine):
            sgie = self.tile_jelement("nvinfer")
            sgie.set_property("config-file-path", "/opt/vehicle-analytics/deepstream/config_secondary.txt")
        else:
            print("Secondary color model not found; continuing with unknown color", flush=True)

        converter = self.tile_jelement("nvvideoconvert")
        osd = self.tile_jelement("nvdsosd")
        sink = self.tile_jelement("fakesink")
        sink.set_property("sync", False)

        source.set_property("uri", source_url)
        source.connect("pad-added", self._on_source_pad, streammux)

        pipeline.add(source)
        pipeline.add(streammux)
        pipeline.add(pgie)
        pipeline.add(tracker)
        if sgie is not None:
            pipeline.add(sgie)
        pipeline.add(converter)
        pipeline.add(osd)
        pipeline.add(sink)

        streammux.link(pgie)
        pgie.link(tracker)
        if sgie is not None:
            tracker.link(sgie)
            sgie.link(converter)
        else:
            tracker.link(converter)
        converter.link(osd)
        osd.link(sink)

        osd.get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER,
            self._line_crossing_probe,
        )
        return pipeline

    def _on_source_pad(self, source, pad, streammux):
        sinkpad = streammux.request_pad_simple("sink_0")
        if sinkpad and not sinkpad.is_linked():
            pad.link(sinkpad)

    def _line_crossing_probe(self, pad, info):
        batch = pyds.gst_buffer_get_nvds_batch_meta(info.get_buffer())
        if not batch:
            return Gst.PadProbeReturn.OK

        l_frame = batch.frame_meta_list
        while l_frame is not None:
            frame = pyds.NvDsFrameMeta.cast(l_frame.data)
            l_obj = frame.obj_meta_list
            while l_obj is not None:
                obj = pyds.NvDsObjectMeta.cast(l_obj.data)
                if obj.class_id != 0:
                    l_obj = l_obj.next
                    continue

                vehicle_id = obj.object_id
                if vehicle_id <= 0:
                    l_obj = l_obj.next
                    continue

                center_x = (obj.rect_params.left + obj.rect_params.width / 2) / frame.source_frame_width
                center_y = (obj.rect_params.top + obj.rect_params.height / 2) / frame.source_frame_height
                side = get_boolean_side(center_x, center_y, self.ax, self.ay, self.bx, self.by)

                previous = self.previous_sides.get(vehicle_id)
                if previous is not None and previous * side < 0:
                    key = (vehicle_id, "in" if side > 0 else "out")
                    if key not in self.counted_ids:
                        color = self._read_secondary_label(obj)
                        self.event_writer.add(vehicle_id, color, key[1])
                        self.counted_ids.add(key)
                self.previous_sides[vehicle_id] = side
                l_obj = l_obj.next
            l_frame = l_frame.next

        return Gst.PadProbeReturn.OK

    @staticmethod
    def _read_secondary_label(obj):
        label = "unknown"
        l_classifier = obj.classifier_meta_list
        while l_classifier is not None:
            classifier = pyds.NvDsClassifierMeta.cast(l_classifier.data)
            if classifier.unique_component_id == 2:
                l_label = classifier.label_info_list
                while l_label is not None:
                    result = pyds.NvDsLabelInfo.cast(l_label.data)
                    if result.result_prob >= 0.5:
                        label = result.result_label
                        l_label = None
                    else:
                        l_label = l_label.next
            else:
                l_classifier = l_classifier.next
                continue
            l_classifier = l_classifier.next
        return label

    def run(self):
        pipeline = self.build()
        loop = GLib.MainLoop()
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message, loop)
        pipeline.set_state(Gst.State.PLAYING)
        try:
            loop.run()
        finally:
            pipeline.set_state(Gst.State.NULL)
            self.event_writer.stop()

    @staticmethod
    def _on_bus_message(bus, message, loop):
        message_type = message.type
        if message_type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            print(f"Pipeline error: {error.message}", flush=True)
            print(debug or "", flush=True)
            loop.quit()
        elif message_type == Gst.MessageType.EOS:
            print("End of stream", flush=True)
            loop.quit()


if __name__ == "__main__":
    Pipeline().run()
