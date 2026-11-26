import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const SOURCE = "traffic";

function Dashboard() {
  const [analytics, setAnalytics] = useState({
    summary: { total: 0, incoming: 0, outgoing: 0 },
    colors: [],
    types: [],
  });
  const [vehicles, setVehicles] = useState([]);
  const [camera, setCamera] = useState({
    running: false,
    camera_open: false,
    model_loaded: false,
    plate_ocr_ready: false,
    speed_unit: "px/s",
    detection_count: 0,
    source: "0",
    database_backend: "SQLite",
    database_error: null,
    error: null,
    frame_warning: null,
  });
  const [error, setError] = useState("");
  const [feedKey, setFeedKey] = useState(0);

  async function refresh() {
    try {
      const [analyticsResponse, vehiclesResponse, cameraResponse] = await Promise.all([
        fetch(`${API}/api/analytics?source_id=${SOURCE}`),
        fetch(`${API}/api/vehicles?source_id=${SOURCE}&limit=100`),
        fetch(`${API}/api/camera/status`),
      ]);
      if (!analyticsResponse.ok || !vehiclesResponse.ok || !cameraResponse.ok) {
        throw new Error("A monitoring service returned an error");
      }
      setAnalytics(await analyticsResponse.json());
      setVehicles((await vehiclesResponse.json()).vehicles);
      setCamera(await cameraResponse.json());
      setError("");
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 2500);
    return () => window.clearInterval(timer);
  }, []);

  const summary = analytics.summary || {};
  const cameraOnline = camera.running && camera.camera_open && camera.model_loaded && !camera.frame_warning;
  const sourceLabel = camera.source?.startsWith("rtsp://") ? "RTSP" : camera.source;

  return (
    <main className="dashboard">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">VA</div>
          <div>
            <p className="eyebrow">VISION ANALYTICS / LIVE</p>
            <h1>Vehicle Operations Center</h1>
          </div>
        </div>
        <div className={`system-status ${cameraOnline ? "online" : "offline"}`}>
          <span className="pulse" />
          {cameraOnline ? "SYSTEM ONLINE" : "SYSTEM DEGRADED"}
        </div>
      </header>

      {error && <div className="error">{error}</div>}

      <section className="metrics" aria-label="Vehicle metrics">
        <article>
          <span className="metric-label">TOTAL VEHICLES</span>
          <strong>{summary.total ?? 0}</strong>
          <small>CONFIRMED TRACKS</small>
        </article>
        <article>
          <span className="metric-label">INBOUND</span>
          <strong className="cyan">{summary.incoming ?? 0}</strong>
          <small>LINE CROSSINGS</small>
        </article>
        <article>
          <span className="metric-label">OUTBOUND</span>
          <strong className="amber">{summary.outgoing ?? 0}</strong>
          <small>LINE CROSSINGS</small>
        </article>
        <article>
          <span className="metric-label">MODEL</span>
          <strong className="model-value">YOLOv8</strong>
          <small>NANO / ONNX</small>
        </article>
      </section>

      <section className="operations-grid">
        <article className="panel camera-panel">
          <div className="panel-heading">
            <div>
              <p className="panel-kicker">
                CAM-01 / {sourceLabel} / {camera.detection_count ?? 0} DETECTED
              </p>
              <h2>Live Detection Feed</h2>
            </div>
            <div className="feed-controls">
              <span className="fps-indicator">
                CAP {camera.capture_fps ?? 0} / DET {camera.inference_fps ?? 0} FPS
              </span>
              <button className="reload-feed" type="button" onClick={() => setFeedKey((value) => value + 1)}>
                Reconnect
              </button>
            </div>
          </div>
          <div className="video-shell">
            <div className="video-grid" />
            {(camera.error || camera.frame_warning) && (
              <div className="video-error">{camera.error || camera.frame_warning}</div>
            )}
            <img
              key={feedKey}
              className="camera-feed"
              src={`${API}/api/camera/feed?session=${feedKey}`}
              alt="Live vehicle detection camera feed"
            />
          </div>
        </article>

        <aside className="side-column">
          <article className="panel">
            <div className="panel-heading compact">
              <div>
                <p className="panel-kicker">CLASSIFICATION</p>
                <h2>Vehicle Types &amp; Colors</h2>
              </div>
            </div>
            <p className="classification-subheading">VEHICLE TYPES</p>
            {analytics.types?.length ? (
              <div className="color-list">
                {analytics.types.map((item) => (
                  <div className="color-row" key={item.vehicle_type}>
                    <span className="type-indicator" />
                    <span className="color-name">{item.vehicle_type}</span>
                    <strong>{item.count}</strong>
                  </div>
                ))}
              </div>
            ) : <p className="empty">Awaiting detections</p>}
            <p className="classification-subheading">COLORS</p>
            {analytics.colors?.length ? (
              <div className="color-list">
                {analytics.colors.map((item) => (
                  <div className="color-row" key={item.color}>
                    <span className={`swatch ${item.color || "unknown"}`} />
                    <span className="color-name">{item.color || "unknown"}</span>
                    <strong>{item.count}</strong>
                  </div>
                ))}
              </div>
            ) : <p className="empty">Awaiting detections</p>}
          </article>

          <article className="panel service-panel">
            <p className="panel-kicker">PIPELINE STATUS</p>
            <div className="service-row"><span>Camera</span><b>{camera.camera_open ? "CONNECTED" : "OFFLINE"}</b></div>
            <div className="service-row"><span>Inference</span><b>{camera.model_loaded ? "READY" : "OFFLINE"}</b></div>
            <div className="service-row"><span>Plate OCR</span><b>{camera.plate_ocr_ready ? "READY" : "OFFLINE"}</b></div>
            <div className="service-row">
              <span>Database ({camera.database_backend || "SQLite"})</span>
              <b>{camera.database_error ? "ERROR" : "SAVING"}</b>
            </div>
            {camera.database_error && <small className="ocr-error">{camera.database_error}</small>}
            {camera.plate_ocr_error && <small className="ocr-error">{camera.plate_ocr_error}</small>}
            <small className="speed-note">Speed: {camera.speed_unit || "px/s"} (needs road calibration for km/h)</small>
          </article>
        </aside>
      </section>

      <section className="panel table-panel">
        <div className="panel-heading compact">
          <div>
            <p className="panel-kicker">EVENT STREAM</p>
            <h2>Saved Vehicle Detections</h2>
          </div>
          <span className="event-count">{summary.total ?? 0} RECORDS</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>First seen</th><th>Vehicle ID</th><th>Type</th><th>Plate</th><th>Color</th><th>Speed (px/s)</th><th>Last seen</th></tr>
            </thead>
            <tbody>
              {vehicles.slice(0, 3).map((vehicle) => (
                <tr key={vehicle.id}>
                  <td>{new Date(vehicle.first_seen).toLocaleString()}</td>
                  <td><span className="vehicle-id">#{vehicle.vehicle_id}</span></td>
                  <td>{vehicle.vehicle_type || "vehicle"}</td>
                  <td>{vehicle.plate || "Not read"}</td>
                  <td><span className="table-color"><i className={`swatch ${vehicle.color}`} />{vehicle.color || "unknown"}</span></td>
                  <td>{vehicle.speed == null ? "N/A" : Math.round(vehicle.speed)}</td>
                  <td>{new Date(vehicle.last_seen).toLocaleString()}</td>
                </tr>
              ))}
              {!vehicles.length && (
                <tr><td className="empty" colSpan="7">No vehicles have been saved yet</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<Dashboard />);
