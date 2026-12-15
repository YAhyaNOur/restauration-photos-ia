const API_BASE = import.meta.env.VITE_API_BASE || "/api";
const STATIC_BASE = import.meta.env.VITE_STATIC_BASE || "";

export function staticUrl(relativeUrl) {
  if (!relativeUrl) return "";
  if (relativeUrl.startsWith("http")) return relativeUrl;
  return `${STATIC_BASE}${relativeUrl}`;
}

async function fetchJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = err.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  getHealth: () => fetchJson("/health"),
  getModels: () => fetchJson("/models"),
  getProductionModel: () => fetchJson("/models/production"),
  getEvaluation: () => fetchJson("/metrics/evaluation"),
  getGallery: () => fetchJson("/results/gallery"),
  getLatencySummary: () => fetchJson("/monitoring/latency"),
  recordLatency: (payload) =>
    fetchJson("/monitoring/latency", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  checkDrift: (file) => {
    const fd = new FormData();
    fd.append("file", file);
    return fetchJson("/monitoring/drift", { method: "POST", body: fd });
  },
  predict: async (file, outputFormat = "png") => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/predict?output_format=${outputFormat}`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        if (err?.detail) msg = err.detail;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    const blob = await res.blob();
    return {
      imageUrl: URL.createObjectURL(blob),
      latencyMs: res.headers.get("X-Inference-Latency-Ms"),
      inputSize: res.headers.get("X-Input-Size"),
      outputSize: res.headers.get("X-Output-Size"),
      modelStage: res.headers.get("X-Model-Stage"),
      modelEpoch: res.headers.get("X-Model-Epoch"),
      driftSeverity: res.headers.get("X-Drift-Severity"),
    };
  },
};
