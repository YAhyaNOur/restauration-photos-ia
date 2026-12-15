import React, { useState } from "react";
import { BarChart3, Eye, X } from "lucide-react";
import { staticUrl } from "../api";

export default function MetricsAndVisuals({ evaluation, gallery }) {
  const [lightbox, setLightbox] = useState(null);
  const rows = evaluation?.final_test_metrics || [];
  const deltas = evaluation?.comparison_report?.comparison || {};
  const visuals = gallery?.visualizations || [];
  const examples = gallery?.test_examples || [];

  return (
    <div>
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">SRGAN Test PSNR</div>
          <div className="kpi-value">22.97 dB</div>
          <div className="kpi-sub" style={{ color: "#fbbf24" }}>
            {deltas.psnr_delta ? `${deltas.psnr_delta.toFixed(2)} dB vs SRResNet` : "Pixel fidelity"}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">SRGAN Test SSIM</div>
          <div className="kpi-value">0.5396</div>
          <div className="kpi-sub" style={{ color: "#fbbf24" }}>
            {deltas.ssim_delta ? `${deltas.ssim_delta.toFixed(4)} vs SRResNet` : "Structural index"}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">SRGAN Test LPIPS ↓</div>
          <div className="kpi-value" style={{ color: "#34d399" }}>
            0.4332
          </div>
          <div className="kpi-sub">-25.7% perceptual gain vs SRResNet</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">SRGAN Test FID ↓</div>
          <div className="kpi-value" style={{ color: "#34d399" }}>
            194.17
          </div>
          <div className="kpi-sub">-11.9% distribution gain vs SRResNet</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <BarChart3 size={18} color="#38bdf8" />
            Unified DIV2K Test Evaluation (400 patches, 4 crops/image)
          </span>
          <span className="pill ok">Run 2 — Best Epoch 18 (val_lpips)</span>
        </div>

        <div style={{ overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>PSNR (dB) ↑</th>
                <th>SSIM ↑</th>
                <th>LPIPS (AlexNet) ↓</th>
                <th>FID (Inception 2048-d) ↓</th>
                <th>Patches</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.model} className={r.model === "SRGAN" ? "highlight" : ""}>
                  <td>
                    <strong>{r.model}</strong>
                  </td>
                  <td className="mono">{Number(r.psnr).toFixed(4)}</td>
                  <td className="mono">{Number(r.ssim).toFixed(4)}</td>
                  <td className="mono">{Number(r.lpips).toFixed(4)}</td>
                  <td className="mono">{Number(r.fid).toFixed(2)}</td>
                  <td className="mono">{r.n_patches}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <Eye size={18} color="#a78bfa" />
            Run 2 Training & Comparison Figures
          </span>
          <span className="pill info">Click any figure to zoom</span>
        </div>
        <div className="gallery-grid">
          {visuals.map((v) => (
            <div key={v.name} className="gallery-item" onClick={() => setLightbox(v)}>
              <img src={staticUrl(v.url)} alt={v.name} loading="lazy" />
              <div className="caption mono">{v.name}</div>
            </div>
          ))}
        </div>
      </div>

      {examples.length > 0 && (
        <div className="card">
          <div className="card-title">
            <span>Qualitative Test Comparisons (Bicubic | SRResNet | SRGAN | HR)</span>
          </div>
          <div className="gallery-grid">
            {examples.map((ex) => (
              <div key={ex.name} className="gallery-item" onClick={() => setLightbox(ex)}>
                <img src={staticUrl(ex.url)} alt={ex.name} loading="lazy" />
                <div className="caption mono">{ex.name}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {lightbox && (
        <div className="lightbox" onClick={() => setLightbox(null)}>
          <div className="lightbox-inner" onClick={(e) => e.stopPropagation()}>
            <div className="card-title" style={{ marginBottom: 10 }}>
              <span className="mono">{lightbox.name}</span>
              <button type="button" className="btn" onClick={() => setLightbox(null)}>
                <X size={16} /> Close
              </button>
            </div>
            <img src={staticUrl(lightbox.url)} alt={lightbox.name} />
          </div>
        </div>
      )}
    </div>
  );
}
