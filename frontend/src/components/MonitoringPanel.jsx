import React, { useRef, useState } from "react";
import { Activity, AlertTriangle, RefreshCw, ShieldCheck, Upload } from "lucide-react";
import { api, staticUrl } from "../api";

export default function MonitoringPanel({ initialLatency, samplePatches = [] }) {
  const fileRef = useRef(null);
  const [latency, setLatency] = useState(initialLatency);
  const [driftReport, setDriftReport] = useState(null);
  const [loadingDrift, setLoadingDrift] = useState(false);
  const [error, setError] = useState("");

  async function refreshLatency() {
    try {
      const data = await api.getLatencySummary();
      setLatency(data.summary);
    } catch (e) {
      setError(e.message);
    }
  }

  async function sendTestTelemetry() {
    try {
      const data = await api.recordLatency({
        latency_ms: 142.5,
        input_width: 64,
        input_height: 64,
        device: "cpu",
        image_id: "ui_telemetry_ping",
      });
      setLatency(data.summary);
    } catch (e) {
      setError(e.message);
    }
  }

  async function runDriftFile(file) {
    if (!file) return;
    setLoadingDrift(true);
    setError("");
    try {
      const rep = await api.checkDrift(file);
      setDriftReport(rep);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoadingDrift(false);
    }
  }

  async function checkPresetDrift(item) {
    const res = await fetch(staticUrl(item.url));
    const blob = await res.blob();
    await runDriftFile(new File([blob], item.name, { type: "image/png" }));
  }

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <Activity size={18} color="#38bdf8" />
            Inference Latency Telemetry
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn" onClick={refreshLatency}>
              <RefreshCw size={14} /> Refresh
            </button>
            <button type="button" className="btn primary" onClick={sendTestTelemetry}>
              Ping Telemetry
            </button>
          </div>
        </div>

        <div className="grid-4" style={{ marginBottom: 0 }}>
          <div className="kpi-card">
            <div className="kpi-label">Requests</div>
            <div className="kpi-value">{latency?.count ?? 0}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Mean Latency</div>
            <div className="kpi-value">{Number(latency?.mean_ms || 0).toFixed(1)} ms</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">p95 Latency</div>
            <div className="kpi-value">{Number(latency?.p95_ms || 0).toFixed(1)} ms</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">SLA Breaches</div>
            <div className="kpi-value" style={{ color: (latency?.sla_breach_count || 0) > 0 ? "#fb7185" : "#34d399" }}>
              {latency?.sla_breach_count ?? 0}
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <AlertTriangle size={18} color="#fbbf24" />
            Input Data Drift Detector (DIV2K Reference)
          </span>
          <button type="button" className="btn" onClick={() => fileRef.current?.click()} disabled={loadingDrift}>
            <Upload size={14} /> {loadingDrift ? "Checking..." : "Upload Image"}
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => runDriftFile(e.target.files?.[0])}
          />
        </div>

        {samplePatches.length > 0 && (
          <div className="preset-row" style={{ marginTop: 0, marginBottom: 14 }}>
            {samplePatches.map((item) => (
              <button key={item.name} type="button" className="preset-chip" onClick={() => checkPresetDrift(item)}>
                Check {item.name}
              </button>
            ))}
          </div>
        )}

        {error && <div className="alert err">{error}</div>}

        {!driftReport ? (
          <p style={{ color: "#94a3b8", fontSize: "0.86rem" }}>
            Upload an input LR image or click a preset patch to run{" "}
            <code className="mono">POST /monitoring/drift</code> against{" "}
            <code className="mono">reference_drift_profile.json</code>.
          </p>
        ) : (
          <div className="kv-list">
            <div className="kv-row">
              <span>Sample / Severity</span>
              <span className={`pill ${driftReport.severity === "OK" ? "ok" : driftReport.severity === "WARNING" ? "warn" : "err"}`}>
                <ShieldCheck size={13} /> {driftReport.sample_id} — {driftReport.severity}
              </span>
            </div>
            <div className="kv-row">
              <span>Luminance PSI</span>
              <span className="mono">{driftReport.metrics.luminance_psi.toFixed(4)}</span>
            </div>
            <div className="kv-row">
              <span>Max Channel Mean Shift</span>
              <span className="mono">{driftReport.metrics.max_channel_mean_shift.toFixed(4)}</span>
            </div>
            <div className="kv-row">
              <span>Max Channel Std Shift</span>
              <span className="mono">{driftReport.metrics.max_channel_std_shift.toFixed(4)}</span>
            </div>
            <div className="kv-row">
              <span>Sharpness Relative Shift</span>
              <span className="mono">{driftReport.metrics.sharpness_rel_shift.toFixed(4)}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
