# Real-Time Vehicle Analytics Pipeline

Reference implementation for a recruitment assignment that ingests an RTSP or HLS-compatible video source, performs vehicle detection, tracking, color classification, and line-crossing analytics, persists events in PostgreSQL, and visualizes them in React.

## Architecture

```text
camera/video -> MediaMTX RTSP/HLS -> DeepStream (Python)
                                      |  nvstreammux
                                      |  primary nvinfer: vehicle detection
                                      |  nvtracker: stable object ID
                                      |  secondary nvinfer: vehicle color
                                      |  line-crossing probe
                                      v
                                   event queue -> PostgreSQL
                                                      ^
                                                      |
                                            API (FastAPI) -> React
```

MediaMTX may expose HLS to the optional web player. The React application uses the API rather than connecting to PostgreSQL directly.

## Repository layout

```text
docker-compose.yml       MediaMTX, PostgreSQL, API, and optional frontend
deepstream/              DeepStream Python application and engine configs
api/                     FastAPI analytics service
frontend/                React dashboard
scripts/                 Local stream and helper commands
models/                  User-supplied model artifacts and labels
```

## Prerequisites

### Native NVIDIA path

- Ubuntu 22.04 or supported NVIDIA DeepStream host
- NVIDIA driver and container runtime
- DeepStream SDK 7.x
- Python 3.10, GStreamer and PyDS bindings
- PostgreSQL 16 or Docker PostgreSQL
- Node.js 20+
- FFmpeg

### Docker path

- Docker Engine
- Docker Compose
- NVIDIA Container Toolkit for the DeepStream service
- Node.js 20+ only when running the frontend outside Docker

Model files are intentionally not committed. Supply compatible TensorRT or ONNX artifacts under `models/`.

## Quick start

1. Copy environment configuration:

   ```bash
   cp .env.example .env
   ```

2. Place a traffic source at `data/sample.mp4`, or set `CAMERA_SOURCE` to a traffic camera RTSP URL. Docker Compose defaults to `rtsp://mediamtx:8554/traffic`; running the API directly defaults to webcam device `0`.

3. Start MediaMTX, PostgreSQL, and the API:

   ```bash
   docker compose up -d mediamtx postgres api
   ```

4. In a separate terminal, publish the MP4 as RTSP:

   ```bash
   ffmpeg -re -stream_loop -1 -i data/sample.mp4 \
     -c copy -f rtsp rtsp://localhost:8554/traffic
   ```

   For local native API use, set the source explicitly before starting Uvicorn:

   ```powershell
   $env:CAMERA_SOURCE = "rtsp://127.0.0.1:8554/traffic"
   ```

   For a USB webcam, set `$env:CAMERA_SOURCE = "0"` instead. Restart the API after changing the source.

5. Start the React dashboard:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

The dashboard is available at `http://127.0.0.1:5173`; the API is at `http://127.0.0.1:8000` for local development and Docker deployments.

On Windows, install API dependencies and preserve the DirectML detector provider with:

```powershell
.\scripts\setup-api.ps1
```

## Native DeepStream pipeline

Install the SDK and PyDS, then configure model paths:

```bash
export PGHOST=localhost
export PGDATABASE=vehicle_analytics
export PGUSER=vehicle
export PGPASSWORD=vehicle
export INPUT_RTSP_URL=rtsp://localhost:8554/traffic

python3 deepstream/app.py
```

The application uses `NV_DS_INFER_REQUEST` secondary inference with vehicle-class filtering. Replace the example model paths in `deepstream/config_primary.txt` and `deepstream/config_secondary.txt` with artifacts obtained for your use case.

## Docker DeepStream

This repository includes a DeepStream service definition as a deployment target. NVIDIA's published DeepStream container tags vary by SDK release; set `DEEPSTREAM_IMAGE` in `.env` to the tag available on the host:

```bash
docker compose up -d deepstream
```

The container requires GPU access and host-mounted model, source, and PyDS configuration paths.

## Database

The database stores each confirmed vehicle track and its type in `vehicle_sightings` and line crossings in `vehicle_events`. The COCO YOLOv8 model detects bicycles, cars, motorcycles, buses, and trucks. Tracks must be detected in three inference frames before they are saved; very dark camera frames are skipped and reported in the live feed:

```sql
vehicle_sightings: id, session_id, vehicle_id, color, plate, speed, first_seen, last_seen, source_id
vehicle_events: id, vehicle_id, color, plate, speed, timestamp, direction, source_id
```

Vehicle totals count saved sightings; inbound/outbound totals count line crossings. A unique database key prevents duplicate sightings for a tracker in one API session.
Native runs persist to `api/vehicle_analytics.db`; Docker runs persist in the `postgres-data` volume.

## API

- `GET /health`
- `GET /api/events?limit=100&source_id=traffic`
- `GET /api/vehicles?limit=100&source_id=traffic`
- `GET /api/analytics?source_id=traffic&from=ISO-8601&to=ISO-8601`

The API supports CORS for local React development.

Vehicle color is estimated from the detected vehicle body. Plate reading uses RapidOCR and validates the result against the configured plate format (`PLATE_COUNTRY=IN` by default); recognition depends on the plate being large and clear enough in the camera image. Vehicle speed is currently shown in pixels per second. A measured road-distance calibration is required before reporting real-world speed in km/h.

## Line-crossing configuration

Set `LINE_X1`, `LINE_Y1`, `LINE_X2`, `LINE_Y2`, and optional line directions in `.env`. Coordinates are normalized values from `0.0` to `1.0` in pipeline stream dimensions.

The probe:

1. Reads tracked objects at `gst.Element.PAD_PROBE_TYPE_BUFFER`.
2. Computes the previous and current center relative to the configured directed line.
3. Emits once when a tracker ID changes sides.
4. Maps positive/negative crossings to `in` and `out`.
5. Enqueues a database event rather than blocking the GStreamer thread.

## Walkthrough checklist

- Introduce goals and explain architecture.
- Demonstrate MediaMTX publishing and the RTSP/HLS streams.
- Show the DeepStream pipeline with detector, tracker, and secondary output.
- Cross an object over the line and show a new PostgreSQL record.
- Show live counters and recent events in React.
- Explain deduplication, configuration, and model limitations.
