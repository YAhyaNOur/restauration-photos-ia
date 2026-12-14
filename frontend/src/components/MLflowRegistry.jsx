import React from "react";
import { CheckCircle2, Database, GitBranch, Layers } from "lucide-react";

export default function MLflowRegistry({ modelsData, productionData, runInfo }) {
  const registered = modelsData?.registered_models || [];

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <CheckCircle2 size={18} color="#34d399" />
            Active Production Checkpoint
          </span>
          <span className="pill ok">{productionData?.stage || "Production"}</span>
        </div>

        <div className="kv-list">
          <div className="kv-row">
            <span>Registered Model</span>
            <span className="mono">{productionData?.registered_model_name || "SR_SuperResolution_Generator"}</span>
          </div>
          <div className="kv-row">
            <span>Selected Epoch</span>
            <span className="mono">Epoch {productionData?.epoch ?? 18} (val_lpips)</span>
          </div>
          <div className="kv-row">
            <span>Resolved Via</span>
            <span className="mono">{productionData?.resolved_via || "mlflow_registry"}</span>
          </div>
          <div className="kv-row">
            <span>Checkpoint Path</span>
            <span className="mono">{productionData?.relative_checkpoint_path || "checkpoints/srgan_generator_best.pt"}</span>
          </div>
          <div className="kv-row">
            <span>SHA-256 Verified</span>
            <span className="mono" style={{ color: "#34d399" }}>
              {productionData?.checksum_verified ? "YES" : "NO"} (
              {String(productionData?.checkpoint_sha256 || "").slice(0, 14)}...)
            </span>
          </div>
          <div className="kv-row">
            <span>Training Device</span>
            <span className="mono">
              {runInfo?.gpu_name || "Tesla T4"} ({runInfo?.epochs_completed || 20} epochs,{" "}
              {runInfo?.training_duration_seconds ? `${(runInfo.training_duration_seconds / 60).toFixed(1)} min` : "—"})
            </span>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <Database size={18} color="#38bdf8" />
            MLflow Model Registry Versions
          </span>
          <span className="pill info">Staging & Production</span>
        </div>

        {registered.length === 0 ? (
          <p style={{ color: "#94a3b8", fontSize: "0.88rem" }}>
            No MLflow registry versions loaded. Run{" "}
            <code className="mono">python scripts/register_existing_run_to_mlflow.py</code> to populate{" "}
            <code className="mono">mlflow.db</code>.
          </p>
        ) : (
          registered.map((rm) => (
            <div key={rm.name} style={{ marginBottom: 14 }}>
              <div style={{ fontWeight: 700, marginBottom: 8 }}>{rm.name}</div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Ver.</th>
                    <th>Stage</th>
                    <th>Model</th>
                    <th>Test PSNR / LPIPS</th>
                  </tr>
                </thead>
                <tbody>
                  {rm.versions.map((v) => (
                    <tr key={v.version} className={v.stage === "Production" ? "highlight" : ""}>
                      <td className="mono">v{v.version}</td>
                      <td>
                        <span className={`pill ${v.stage === "Production" ? "ok" : "warn"}`}>{v.stage}</span>
                      </td>
                      <td className="mono">{v.tags?.model_type || "—"}</td>
                      <td className="mono">
                        {v.tags?.test_psnr || "—"} dB / {v.tags?.test_lpips || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))
        )}
      </div>

      <div className="card" style={{ gridColumn: "1 / -1" }}>
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <Layers size={18} color="#a78bfa" />
            End-to-End MLOps Pipeline (DVC + MLflow + CI/CD)
          </span>
          <span className="pill info">
            <GitBranch size={13} /> person2-srgan-final
          </span>
        </div>
        <p style={{ color: "#94a3b8", fontSize: "0.88rem", lineHeight: 1.6, margin: 0 }}>
          <strong style={{ color: "#f1f5f9" }}>DVC DAG (7 stages):</strong>{" "}
          <code className="mono">split</code> + <code className="mono">degrade_train</code> +{" "}
          <code className="mono">degrade_valid</code> {"->"} <code className="mono">train</code> (SRResNet) {"->"}{" "}
          <code className="mono">evaluate</code> + <code className="mono">train_srgan</code> {"->"}{" "}
          <code className="mono">evaluate_srgan</code>. Data (<code className="mono">3.98 GB</code> DIV2K) is
          versioned via <code className="mono">data/raw.dvc</code> on Google Drive; GitHub Actions validates{" "}
          <code className="mono">flake8</code>, <code className="mono">black</code>,{" "}
          <code className="mono">pytest</code>, and <code className="mono">docker-build</code>.
        </p>
      </div>
    </div>
  );
}
