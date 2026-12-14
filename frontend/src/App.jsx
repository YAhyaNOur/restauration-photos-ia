import React, { useEffect, useState } from "react";
import { Activity, BarChart3, Cpu, Database, Sparkles } from "lucide-react";
import { api } from "./api";
import MLflowRegistry from "./components/MLflowRegistry";
import MetricsAndVisuals from "./components/MetricsAndVisuals";
import MonitoringPanel from "./components/MonitoringPanel";
import StudioRestore from "./components/StudioRestore";

const TABS = [
  { id: "studio", label: "Restore Studio", icon: Sparkles },
  { id: "metrics", label: "Evaluation & Figures", icon: BarChart3 },
  { id: "mlflow", label: "MLflow Registry", icon: Database },
  { id: "monitoring", label: "Monitoring & Drift", icon: Activity },
];

export default function App() {
  const [tab, setTab] = useState("studio");
  const [health, setHealth] = useState(null);
  const [modelsData, setModelsData] = useState(null);
  const [productionData, setProductionData] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [gallery, setGallery] = useState(null);
  const [latency, setLatency] = useState(null);
  const [backendError, setBackendError] = useState("");

  useEffect(() => {
    async function loadAll() {
      try {
        const [h, m, p, ev, gal, lat] = await Promise.all([
          api.getHealth(),
          api.getModels().catch(() => null),
          api.getProductionModel().catch(() => null),
          api.getEvaluation().catch(() => null),
          api.getGallery().catch(() => null),
          api.getLatencySummary().catch(() => null),
        ]);
        setHealth(h);
        setModelsData(m);
        setProductionData(p);
        setEvaluation(ev);
        setGallery(gal);
        setLatency(lat?.summary || null);
      } catch (e) {
        setBackendError(e.message);
      }
    }
    loadAll();
  }, []);

  const apiPillClass = !health ? "err" : health.status === "ok" ? "ok" : "warn";
  const apiPillText = !health
    ? "API Offline"
    : health.status === "ok"
      ? `API Online • ${health.stage} Ep.${health.epoch}`
      : "API Degraded (No Checkpoint)";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Cpu size={22} />
          </div>
          <div>
            <h1>SRGAN x4 — Photo Restoration & MLOps Studio</h1>
            <p>DIV2K Super-Resolution • FastAPI + MLflow Registry + Drift Monitoring</p>
          </div>
        </div>

        <div className="status-group">
          <span className={`pill ${apiPillClass}`}>{apiPillText}</span>
          <span className="pill info">Test LPIPS 0.4332 • FID 194.17</span>
        </div>
      </header>

      {backendError && (
        <div className="alert err" style={{ marginBottom: 18 }}>
          Could not reach FastAPI backend ({backendError}). Start it with:{" "}
          <code className="mono">python -m uvicorn backend.app.main:app --port 8000</code>
        </div>
      )}

      <nav className="nav-tabs">
        {TABS.map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              type="button"
              className={`tab-btn ${tab === t.id ? "active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              <Icon size={16} />
              {t.label}
            </button>
          );
        })}
      </nav>

      {tab === "studio" && <StudioRestore samplePatches={gallery?.sample_lr_patches || []} />}
      {tab === "metrics" && <MetricsAndVisuals evaluation={evaluation} gallery={gallery} />}
      {tab === "mlflow" && (
        <MLflowRegistry
          modelsData={modelsData}
          productionData={productionData}
          runInfo={evaluation?.run_info}
        />
      )}
      {tab === "monitoring" && (
        <MonitoringPanel initialLatency={latency} samplePatches={gallery?.sample_lr_patches || []} />
      )}

      <footer className="footer">
        Restauration Photos IA • Branch <code className="mono">person2-srgan-final</code> • Model:{" "}
        <code className="mono">SR_SuperResolution_Generator</code>
      </footer>
    </div>
  );
}
