"""Inference latency and image data-drift monitoring for the Production SR model."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import mlflow
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from scipy import stats

from src.mlops.mlflow_standard import configure_mlflow, get_tracking_uri
from src.mlops.paths import ROOT_DIR
from src.mlops.production_model import DEFAULT_MODEL_NAME, load_production_model

MONITORING_EXPERIMENT = "SR_Monitoring"
DRIFT_FEATURES = ("r_mean", "g_mean", "b_mean", "brightness", "contrast", "sharpness", "noise_hf")


def extract_image_features(image: Image.Image) -> Dict[str, float]:
    """Extract normalized photometric, sharpness, and high-frequency noise features from an LR image."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    dx = np.diff(gray, axis=1, prepend=gray[:, :1])
    dy = np.diff(gray, axis=0, prepend=gray[:1, :])
    grad_mag = np.sqrt(dx**2 + dy**2)

    # Discrete Laplacian high-pass residual for noise / compression artifacts
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )

    return {
        "width": float(w),
        "height": float(h),
        "r_mean": float(arr[:, :, 0].mean()),
        "g_mean": float(arr[:, :, 1].mean()),
        "b_mean": float(arr[:, :, 2].mean()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(grad_mag.mean()),
        "noise_hf": float(lap.std()),
    }


def tile_image_to_patches(image: Image.Image, patch_size: int = 64) -> List[Image.Image]:
    """Slice an image into non-overlapping square patches of size patch_size."""
    w, h = image.size
    patches: List[Image.Image] = []
    for y in range(0, h - patch_size + 1, patch_size):
        for x in range(0, w - patch_size + 1, patch_size):
            patches.append(image.crop((x, y, x + patch_size, y + patch_size)))
    return patches


def build_reference_profile(
    images: Iterable[Image.Image],
    out_path: Optional[Path] = None,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Build baseline feature statistics and quantile bin edges from reference LR images."""
    rows = [extract_image_features(img) for img in images]
    if not rows:
        raise ValueError("Cannot build reference profile from an empty image collection.")

    features: Dict[str, Any] = {}
    for feat in DRIFT_FEATURES:
        vals = np.array([r[feat] for r in rows], dtype=np.float64)
        edges = np.quantile(vals, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = -np.inf
        edges[-1] = np.inf
        # Keep unique interior edges to prevent empty duplicate-edge bins on flat distributions
        unique_edges = [float(edges[0])]
        for e in edges[1:-1]:
            if float(e) > unique_edges[-1]:
                unique_edges.append(float(e))
        unique_edges.append(float(edges[-1]))

        features[feat] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "bin_edges": unique_edges,
            "sample_values": [float(v) for v in vals],
        }

    profile = {
        "n_samples": len(rows),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "features": features,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def compute_psi(ref_values: List[float], cur_values: List[float], bin_edges: List[float]) -> float:
    """Compute Population Stability Index with Laplace smoothing for small-batch stability."""
    edges = np.array(bin_edges, dtype=np.float64)
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(np.asarray(ref_values, dtype=np.float64), bins=edges)
    cur_counts, _ = np.histogram(np.asarray(cur_values, dtype=np.float64), bins=edges)

    n_bins = len(ref_counts)
    ref_pct = (ref_counts + 0.5) / (ref_counts.sum() + 0.5 * n_bins)
    cur_pct = (cur_counts + 0.5) / (cur_counts.sum() + 0.5 * n_bins)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_data_drift(
    reference_profile: Dict[str, Any],
    batch_features: List[Dict[str, float]],
    psi_threshold: float = 0.25,
    ks_alpha: float = 0.01,
    z_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Detect input image distribution drift using PSI, Kolmogorov-Smirnov test, and z-score shift."""
    if not batch_features:
        raise ValueError("batch_features must contain at least one observation.")

    feature_reports: Dict[str, Any] = {}
    drifted_features: List[str] = []

    for feat, ref in reference_profile["features"].items():
        cur_vals = [float(row[feat]) for row in batch_features]
        cur_arr = np.asarray(cur_vals, dtype=np.float64)
        ref_vals = ref["sample_values"]

        psi = compute_psi(ref_vals, cur_vals, ref["bin_edges"])
        ks_res = stats.ks_2samp(ref_vals, cur_vals)
        ref_std = max(float(ref["std"]), 1e-6)
        mean_shift_z = abs(float(cur_arr.mean()) - float(ref["mean"])) / ref_std

        is_drifted = bool(
            (psi >= psi_threshold and (ks_res.pvalue < 0.10 or mean_shift_z >= 0.5))
            or psi >= psi_threshold * 2.0
            or (ks_res.pvalue < ks_alpha and mean_shift_z >= 1.0)
            or mean_shift_z >= z_threshold
        )
        if is_drifted:
            drifted_features.append(feat)

        feature_reports[feat] = {
            "ref_mean": float(ref["mean"]),
            "ref_std": float(ref["std"]),
            "cur_mean": float(cur_arr.mean()),
            "cur_std": float(cur_arr.std(ddof=1)) if len(cur_arr) > 1 else 0.0,
            "psi": psi,
            "ks_stat": float(ks_res.statistic),
            "ks_pvalue": float(ks_res.pvalue),
            "mean_shift_z": float(mean_shift_z),
            "drifted": is_drifted,
        }

    n_drifted = len(drifted_features)
    max_psi = max(v["psi"] for v in feature_reports.values())
    drift_detected = bool(n_drifted >= 2 or max_psi >= psi_threshold * 2.0)
    if drift_detected:
        status = "ALERT"
    elif n_drifted == 1 or max_psi >= 0.20:
        status = "WARNING"
    else:
        status = "OK"

    return {
        "n_reference": int(reference_profile["n_samples"]),
        "n_current": len(batch_features),
        "thresholds": {"psi": psi_threshold, "ks_alpha": ks_alpha, "z": z_threshold},
        "status": status,
        "drift_detected": drift_detected,
        "num_drifted_features": n_drifted,
        "drifted_features": drifted_features,
        "max_psi": float(max_psi),
        "features": feature_reports,
    }


@torch.no_grad()
def benchmark_inference(
    model: torch.nn.Module,
    images: List[Image.Image],
    device: torch.device,
    warmup: int = 2,
    sla_ms: float = 250.0,
    log_jsonl_path: Optional[Path] = None,
    model_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Measure per-image inference latency and throughput without re-training."""
    model.eval()
    tensors = [TF.to_tensor(img.convert("RGB")).unsqueeze(0).to(device) for img in images]
    if not tensors:
        raise ValueError("No images provided for inference benchmarking.")

    for i in range(min(warmup, len(tensors))):
        _ = model(tensors[i])
        if device.type == "cuda":
            torch.cuda.synchronize()

    latencies_ms: List[float] = []
    events: List[Dict[str, Any]] = []
    for idx, (img, x) in enumerate(zip(images, tensors)):
        t0 = time.perf_counter()
        y = torch.clamp(model(x), 0.0, 1.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        feats = extract_image_features(img)
        events.append(
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "sample_index": idx,
                "model_name": (model_meta or {}).get("model_name", DEFAULT_MODEL_NAME),
                "model_version": (model_meta or {}).get("version", "unknown"),
                "device": str(device),
                "input_size": [int(x.shape[3]), int(x.shape[2])],
                "output_size": [int(y.shape[3]), int(y.shape[2])],
                "latency_ms": round(elapsed_ms, 3),
                "sla_ok": elapsed_ms <= sla_ms,
                "features": {k: round(feats[k], 5) for k in DRIFT_FEATURES},
            }
        )

    if log_jsonl_path is not None:
        log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_jsonl_path, "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_s = float(arr.sum() / 1000.0)
    breaches = int(np.sum(arr > sla_ms))
    return {
        "n_inferences": len(latencies_ms),
        "device": str(device),
        "input_resolution": f"{tensors[0].shape[3]}x{tensors[0].shape[2]}",
        "output_resolution": f"{tensors[0].shape[3] * 4}x{tensors[0].shape[2] * 4}",
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "throughput_img_per_sec": float(len(arr) / max(total_s, 1e-6)),
        "sla_threshold_ms": float(sla_ms),
        "sla_breaches": breaches,
        "sla_ok": breaches == 0,
        "latencies_ms": [round(float(v), 3) for v in latencies_ms],
    }


class InferenceMonitor:
    """Reusable runtime monitor for API requests (latency + rolling feature logging)."""

    def __init__(
        self,
        log_jsonl_path: Path,
        reference_profile_path: Optional[Path] = None,
        sla_ms: float = 250.0,
    ):
        self.log_jsonl_path = Path(log_jsonl_path)
        self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.sla_ms = sla_ms
        self.reference_profile = (
            json.loads(Path(reference_profile_path).read_text(encoding="utf-8"))
            if reference_profile_path and Path(reference_profile_path).exists()
            else None
        )

    def observe(self, image: Image.Image, predict_fn, model_version: str = "production"):
        """Execute predict_fn(image), measure latency, log telemetry, and return (output, record)."""
        feats = extract_image_features(image)
        t0 = time.perf_counter()
        output = predict_fn(image)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_version": model_version,
            "latency_ms": round(latency_ms, 3),
            "sla_ok": latency_ms <= self.sla_ms,
            "input_size": [int(feats["width"]), int(feats["height"])],
            "features": {k: round(feats[k], 5) for k in DRIFT_FEATURES},
        }
        with open(self.log_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return output, record


def _simulate_drifted_images(images: List[Image.Image], seed: int = 42) -> List[Image.Image]:
    """Create a controlled out-of-distribution batch (darkened, blurred, noisy) for drift validation."""
    rng = np.random.default_rng(seed)
    drifted: List[Image.Image] = []
    for img in images:
        blurred = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.8))
        arr = np.asarray(blurred, dtype=np.float32) / 255.0
        arr[:, :, 0] *= 0.65
        arr[:, :, 1] *= 0.50
        arr[:, :, 2] *= 0.40
        noise = rng.normal(0.0, 0.05, size=arr.shape).astype(np.float32)
        shifted = np.clip(arr + noise, 0.0, 1.0)
        drifted.append(Image.fromarray((shifted * 255.0 + 0.5).astype(np.uint8)))
    return drifted


def _generate_monitoring_figure(
    latency_summary: Dict[str, Any],
    in_dist_drift: Dict[str, Any],
    sim_drift: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Save a 2-panel monitoring summary chart (latency distribution + feature PSI drift)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left panel: Inference latencies
    lats = latency_summary["latencies_ms"]
    axes[0].bar(range(1, len(lats) + 1), lats, color="#2b6cb0", alpha=0.85, label="Batch samples")
    axes[0].axhline(
        latency_summary["mean_ms"],
        color="#2f855a",
        linestyle="--",
        label=f"Mean {latency_summary['mean_ms']:.1f} ms",
    )
    axes[0].axhline(
        latency_summary["p95_ms"],
        color="#dd6b20",
        linestyle=":",
        label=f"P95 {latency_summary['p95_ms']:.1f} ms",
    )
    axes[0].set_title("Production SRGAN Inference Latency (64x64 -> 256x256)")
    axes[0].set_xlabel("Sample #")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Right panel: Feature PSI comparison (in-distribution vs simulated drift)
    feats = list(DRIFT_FEATURES)
    x = np.arange(len(feats))
    width = 0.36
    psi_in = [in_dist_drift["features"][f]["psi"] for f in feats]
    psi_sim = [sim_drift["features"][f]["psi"] for f in feats]
    axes[1].bar(x - width / 2, psi_in, width, color="#38a169", label=f"Real held-out ({in_dist_drift['status']})")
    axes[1].bar(x + width / 2, psi_sim, width, color="#e53e3e", label=f"Simulated shift ({sim_drift['status']})")
    axes[1].axhline(0.25, color="#718096", linestyle="--", label="PSI alert threshold (0.25)")
    axes[1].set_title("Data Drift Detection (Population Stability Index)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(feats, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("PSI")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_monitoring_suite(
    tracking_uri: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    sla_ms: float = 250.0,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run latency benchmarking and data-drift monitoring on the Production model using existing images."""
    base = root or ROOT_DIR
    uri = get_tracking_uri(tracking_uri=tracking_uri, root=base)
    configure_mlflow(tracking_uri=uri, root=base)

    model, device, model_info = load_production_model(model_name=model_name, tracking_uri=uri, root=base)

    # Gather all available real DIV2K LR patches across multiple validation images
    lr_patch_paths = sorted((base / "results/images/lr").glob("*.png"))
    all_real_images = [Image.open(p).convert("RGB") for p in lr_patch_paths]

    for full_name in ("val_0801_LR.png", "val_0802_LR.png"):
        full_path = base / "results/images/full_images" / full_name
        if full_path.exists():
            all_real_images.extend(tile_image_to_patches(Image.open(full_path).convert("RGB"), patch_size=64))

    # Stratified split across all pooled patches so reference and held-out represent the same distribution
    ref_images = all_real_images[0::2]
    cur_real_images = all_real_images[1::2]
    if not cur_real_images:
        cur_real_images = ref_images

    # Build/save reference profile
    mon_dir = base / "results" / "monitoring"
    mon_dir.mkdir(parents=True, exist_ok=True)
    ref_profile_path = mon_dir / "reference_profile.json"
    reference_profile = build_reference_profile(ref_images, out_path=ref_profile_path)

    # Benchmark inference latency using the real 64x64 patches (repeated cleanly to 18 runs for stable percentiles)
    bench_patches = (lr_patch_paths and [Image.open(p).convert("RGB") for p in lr_patch_paths] * 3) or ref_images[:12]
    jsonl_path = mon_dir / "inference_metrics.jsonl"
    latency_summary = benchmark_inference(
        model=model,
        images=bench_patches,
        device=device,
        warmup=2,
        sla_ms=sla_ms,
        log_jsonl_path=jsonl_path,
        model_meta=model_info,
    )

    # Drift evaluation: 1) real held-out DIV2K LR patches, 2) controlled simulated drift batch
    real_features = [extract_image_features(img) for img in cur_real_images]
    in_dist_drift = detect_data_drift(reference_profile, real_features)

    drifted_images = _simulate_drifted_images(cur_real_images)
    drifted_features = [extract_image_features(img) for img in drifted_images]
    sim_drift = detect_data_drift(reference_profile, drifted_features)

    fig_path = base / "results" / "figures" / "monitoring_summary.png"
    _generate_monitoring_figure(latency_summary, in_dist_drift, sim_drift, fig_path)

    drift_report = {
        "in_distribution_real": in_dist_drift,
        "simulated_drift_validation": sim_drift,
    }
    drift_report_path = mon_dir / "drift_report.json"
    drift_report_path.write_text(json.dumps(drift_report, indent=2), encoding="utf-8")

    monitoring_report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "production_model": {
            "model_name": model_info.get("model_name"),
            "version": model_info.get("version"),
            "stage": model_info.get("stage"),
            "model_family": model_info.get("model_family"),
            "checkpoint_path": model_info.get("checkpoint_path"),
        },
        "inference_latency": {k: v for k, v in latency_summary.items() if k != "latencies_ms"},
        "data_drift": {
            "in_distribution_status": in_dist_drift["status"],
            "in_distribution_drift_detected": in_dist_drift["drift_detected"],
            "in_distribution_max_psi": in_dist_drift["max_psi"],
            "simulated_drift_status": sim_drift["status"],
            "simulated_drift_detected": sim_drift["drift_detected"],
            "simulated_drift_max_psi": sim_drift["max_psi"],
        },
        "artifacts": {
            "reference_profile": str(ref_profile_path.relative_to(base).as_posix()),
            "drift_report": str(drift_report_path.relative_to(base).as_posix()),
            "inference_log_jsonl": str(jsonl_path.relative_to(base).as_posix()),
            "summary_figure": str(fig_path.relative_to(base).as_posix()),
        },
    }
    report_path = mon_dir / "monitoring_report.json"
    report_path.write_text(json.dumps(monitoring_report, indent=2), encoding="utf-8")

    mlflow.set_experiment(MONITORING_EXPERIMENT)
    with mlflow.start_run(run_name="monitoring_prod_srgan"):
        mlflow.set_tags(
            {
                "project": "restauration-photos-ia",
                "task": "monitoring",
                "model_name": str(model_info.get("model_name")),
                "model_version": str(model_info.get("version")),
                "model_stage": str(model_info.get("stage")),
                "author": "person2",
            }
        )
        mlflow.log_metrics(
            {
                "latency_mean_ms": latency_summary["mean_ms"],
                "latency_p50_ms": latency_summary["p50_ms"],
                "latency_p95_ms": latency_summary["p95_ms"],
                "throughput_img_per_sec": latency_summary["throughput_img_per_sec"],
                "sla_breaches": float(latency_summary["sla_breaches"]),
                "drift_real_max_psi": in_dist_drift["max_psi"],
                "drift_real_num_features": float(in_dist_drift["num_drifted_features"]),
                "drift_sim_max_psi": sim_drift["max_psi"],
                "drift_sim_num_features": float(sim_drift["num_drifted_features"]),
            }
        )
        mlflow.log_artifact(str(report_path), artifact_path="monitoring")
        mlflow.log_artifact(str(drift_report_path), artifact_path="monitoring")
        mlflow.log_artifact(str(jsonl_path), artifact_path="monitoring")
        mlflow.log_artifact(str(fig_path), artifact_path="plots")

    return monitoring_report


def main():
    parser = argparse.ArgumentParser(description="Run inference latency and data-drift monitoring")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--sla-ms", type=float, default=250.0)
    args = parser.parse_args()

    report = run_monitoring_suite(
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
        sla_ms=args.sla_ms,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
