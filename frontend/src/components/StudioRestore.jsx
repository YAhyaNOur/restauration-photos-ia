import React, { useRef, useState } from "react";
import { Download, ImagePlus, Sparkles, SlidersHorizontal, Zap } from "lucide-react";
import { api, staticUrl } from "../api";

export default function StudioRestore({ samplePatches = [] }) {
  const fileRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [splitPct, setSplitPct] = useState(50);
  const [outputFormat, setOutputFormat] = useState("png");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activePreset, setActivePreset] = useState("");

  function handleFile(file, presetName = "") {
    if (!file) return;
    setSelectedFile(file);
    setActivePreset(presetName);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError("");
  }

  async function selectPreset(item) {
    try {
      setError("");
      const res = await fetch(staticUrl(item.url));
      const blob = await res.blob();
      const f = new File([blob], item.name, { type: "image/png" });
      handleFile(f, item.name);
    } catch (e) {
      setError(`Could not load preset ${item.name}: ${e.message}`);
    }
  }

  async function runRestore() {
    if (!selectedFile) return;
    setLoading(true);
    setError("");
    try {
      const out = await api.predict(selectedFile, outputFormat);
      setResult(out);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-title">
          <span>1. Input Low-Resolution Photo</span>
          <span className="pill info">Scale x4</span>
        </div>

        <div
          className="dropzone"
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFile(e.dataTransfer.files?.[0]);
          }}
        >
          <ImagePlus size={30} color="#38bdf8" />
          <p style={{ margin: "10px 0 4px", fontWeight: 600 }}>
            {selectedFile ? selectedFile.name : "Drop a photo here or click to browse"}
          </p>
          <p style={{ margin: 0, fontSize: "0.8rem", color: "#94a3b8" }}>
            PNG / JPEG supported. Tip: small patches (64x64) run fast on CPU.
          </p>
          <input
            ref={fileRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
        </div>

        {samplePatches.length > 0 && (
          <div style={{ marginTop: 14 }}>
            <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
              Quick DIV2K validation LR presets (64x64):
            </div>
            <div className="preset-row">
              {samplePatches.map((item) => (
                <button
                  key={item.name}
                  type="button"
                  className={`preset-chip ${activePreset === item.name ? "active" : ""}`}
                  onClick={() => selectPreset(item)}
                >
                  {item.name}
                </button>
              ))}
            </div>
          </div>
        )}

        <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 18, flexWrap: "wrap" }}>
          <label style={{ fontSize: "0.84rem", color: "#94a3b8" }}>
            Output format:{" "}
            <select
              value={outputFormat}
              onChange={(e) => setOutputFormat(e.target.value)}
              style={{
                background: "#0f172a",
                color: "#f1f5f9",
                border: "1px solid rgba(148,163,184,0.25)",
                borderRadius: 8,
                padding: "6px 10px",
              }}
            >
              <option value="png">PNG (Lossless)</option>
              <option value="jpeg">JPEG</option>
            </select>
          </label>

          <button
            type="button"
            className="btn primary"
            disabled={!selectedFile || loading}
            onClick={runRestore}
          >
            <Sparkles size={16} />
            {loading ? "Restoring x4..." : "Restore with Production SRGAN"}
          </button>
        </div>

        {error && <div className="alert err">{error}</div>}

        <div className="alert warn">
          Runs against <code className="mono">POST /predict</code> using the SHA-256 verified{" "}
          <code className="mono">Production</code> SRGAN checkpoint (Epoch 18).
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <SlidersHorizontal size={17} color="#38bdf8" />
            2. Interactive Before / After Comparison
          </span>
          {result && (
            <a
              className="btn"
              href={result.imageUrl}
              download={`srgan_x4_${selectedFile?.name || "restored"}.${outputFormat}`}
              style={{ textDecoration: "none", padding: "6px 12px", fontSize: "0.8rem" }}
            >
              <Download size={14} /> Download
            </a>
          )}
        </div>

        {!previewUrl ? (
          <div
            style={{
              height: 360,
              display: "grid",
              placeItems: "center",
              color: "#64748b",
              border: "1px dashed rgba(148,163,184,0.2)",
              borderRadius: 12,
            }}
          >
            Select an image or preset patch to preview & restore
          </div>
        ) : result ? (
          <>
            <div className="compare-box">
              <img src={result.imageUrl} alt="SRGAN Super-Resolved" />
              <div className="compare-overlay" style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}>
                <img src={previewUrl} alt="Low-Resolution Input" style={{ imageRendering: "pixelated" }} />
              </div>
              <div className="compare-divider" style={{ left: `${splitPct}%` }} />
              <span className="compare-label left">Input LR</span>
              <span className="compare-label right">SRGAN x4</span>
            </div>
            <input
              type="range"
              min="0"
              max="100"
              value={splitPct}
              onChange={(e) => setSplitPct(Number(e.target.value))}
              className="slider-input"
            />
            <div className="preset-row" style={{ marginTop: 10 }}>
              <span className="pill ok">
                <Zap size={13} /> {Number(result.latencyMs || 0).toFixed(1)} ms
              </span>
              <span className="pill info">
                {result.inputSize} {"->"} {result.outputSize}
              </span>
              <span className="pill info">
                {result.modelStage} (Ep {result.modelEpoch})
              </span>
              <span className={`pill ${result.driftSeverity === "DRIFT" ? "err" : "ok"}`}>
                Drift: {result.driftSeverity}
              </span>
            </div>
          </>
        ) : (
          <div style={{ textAlign: "center" }}>
            <img
              src={previewUrl}
              alt="Selected LR preview"
              style={{
                maxWidth: "100%",
                maxHeight: 340,
                borderRadius: 12,
                imageRendering: "pixelated",
                border: "1px solid rgba(148,163,184,0.2)",
              }}
            />
            <p style={{ color: "#94a3b8", fontSize: "0.84rem", marginTop: 10 }}>
              Ready to run x4 super-resolution. Click <strong>Restore with Production SRGAN</strong>.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
