"""Input data drift monitoring for low-resolution (LR) images prior to SRGAN inference."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from PIL import Image

DEFAULT_DRIFT_THRESHOLDS = {
    "max_channel_mean_shift": 0.15,
    "max_channel_std_shift": 0.12,
    "luminance_psi_warning": 0.10,
    "luminance_psi_critical": 0.25,
    "sharpness_rel_shift_warning": 0.50,
}


def compute_image_stats(image: Image.Image | str | Path, bins: int = 16) -> Dict[str, Any]:
    """Extract lightweight RGB, luminance histogram, and sharpness statistics from an image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            w, h = rgb.size
    else:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        w, h = rgb.size

    channel_mean = arr.mean(axis=(0, 1)).tolist()
    channel_std = arr.std(axis=(0, 1)).tolist()

    # ITU-R BT.601 luminance in [0, 1]
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    hist, _ = np.histogram(luma, bins=bins, range=(0.0, 1.0))
    hist_probs = (hist.astype(np.float64) + 1e-6) / (hist.sum() + bins * 1e-6)

    # Lightweight gradient-energy sharpness proxy (no heavy filtering)
    if h > 1 and w > 1:
        gx = np.diff(luma, axis=1)
        gy = np.diff(luma, axis=0)
        sharpness = float(0.5 * (np.mean(gx**2) + np.mean(gy**2)))
    else:
        sharpness = 0.0

    return {
        "width": int(w),
        "height": int(h),
        "aspect_ratio": float(w / max(1, h)),
        "channel_mean": [float(x) for x in channel_mean],
        "channel_std": [float(x) for x in channel_std],
        "luminance_hist": [float(x) for x in hist_probs.tolist()],
        "sharpness_grad_energy": sharpness,
    }


def _compute_psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    """Population Stability Index (PSI) between two normalized histograms."""
    p = np.clip(expected, eps, 1.0)
    q = np.clip(actual, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def build_reference_profile(
    image_paths: Iterable[str | Path],
    output_path: Optional[str | Path] = None,
    bins: int = 16,
    profile_name: str = "DIV2K_LR_Reference",
) -> Dict[str, Any]:
    """Aggregate reference statistics across a set of baseline LR images."""
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("image_paths cannot be empty when building a drift reference profile.")

    stats_list = [compute_image_stats(p, bins=bins) for p in paths]
    means = np.array([s["channel_mean"] for s in stats_list], dtype=np.float64)
    stds = np.array([s["channel_std"] for s in stats_list], dtype=np.float64)
    hists = np.array([s["luminance_hist"] for s in stats_list], dtype=np.float64)
    sharps = np.array([s["sharpness_grad_energy"] for s in stats_list], dtype=np.float64)
    widths = [s["width"] for s in stats_list]
    heights = [s["height"] for s in stats_list]

    mean_hist = hists.mean(axis=0)
    mean_hist = (mean_hist / mean_hist.sum()).tolist()

    profile = {
        "profile_name": profile_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_reference_images": len(stats_list),
        "bins": int(bins),
        "reference_files": [p.name for p in paths],
        "channel_mean_avg": [float(x) for x in means.mean(axis=0).tolist()],
        "channel_mean_std": [float(x) for x in means.std(axis=0).tolist()],
        "channel_std_avg": [float(x) for x in stds.mean(axis=0).tolist()],
        "luminance_hist_avg": [float(x) for x in mean_hist],
        "sharpness_mean": float(sharps.mean()),
        "sharpness_std": float(sharps.std()),
        "width_range": [int(min(widths)), int(max(widths))],
        "height_range": [int(min(heights)), int(max(heights))],
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    return profile


def check_drift(
    sample: Image.Image | str | Path | Dict[str, Any],
    reference_profile: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None,
    sample_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare a single incoming LR image (or its stats) against the reference drift profile."""
    cfg = {**DEFAULT_DRIFT_THRESHOLDS, **(thresholds or {})}
    bins = int(reference_profile.get("bins", 16))
    stats = sample if isinstance(sample, dict) else compute_image_stats(sample, bins=bins)

    ref_mean = np.array(reference_profile["channel_mean_avg"], dtype=np.float64)
    ref_std = np.array(reference_profile["channel_std_avg"], dtype=np.float64)
    ref_hist = np.array(reference_profile["luminance_hist_avg"], dtype=np.float64)
    ref_sharp = float(reference_profile["sharpness_mean"])

    cur_mean = np.array(stats["channel_mean"], dtype=np.float64)
    cur_std = np.array(stats["channel_std"], dtype=np.float64)
    cur_hist = np.array(stats["luminance_hist"], dtype=np.float64)
    cur_sharp = float(stats["sharpness_grad_energy"])

    max_mean_shift = float(np.max(np.abs(cur_mean - ref_mean)))
    max_std_shift = float(np.max(np.abs(cur_std - ref_std)))
    luminance_psi = _compute_psi(ref_hist, cur_hist)
    hist_l1 = float(np.sum(np.abs(cur_hist - ref_hist)))
    sharpness_rel_shift = float(abs(cur_sharp - ref_sharp) / max(ref_sharp, 1e-8))

    reasons: List[str] = []
    severity = "OK"

    if luminance_psi >= cfg["luminance_psi_critical"]:
        severity = "DRIFT"
        reasons.append(f"luminance_psi={luminance_psi:.4f} >= {cfg['luminance_psi_critical']}")
    elif luminance_psi >= cfg["luminance_psi_warning"]:
        severity = "WARNING"
        reasons.append(f"luminance_psi={luminance_psi:.4f} >= {cfg['luminance_psi_warning']}")

    if max_mean_shift >= cfg["max_channel_mean_shift"]:
        severity = "DRIFT"
        reasons.append(f"max_channel_mean_shift={max_mean_shift:.4f} >= {cfg['max_channel_mean_shift']}")

    if max_std_shift >= cfg["max_channel_std_shift"]:
        if severity == "OK":
            severity = "WARNING"
        reasons.append(f"max_channel_std_shift={max_std_shift:.4f} >= {cfg['max_channel_std_shift']}")

    if sharpness_rel_shift >= cfg["sharpness_rel_shift_warning"]:
        if severity == "OK":
            severity = "WARNING"
        reasons.append(f"sharpness_rel_shift={sharpness_rel_shift:.4f} >= {cfg['sharpness_rel_shift_warning']}")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_id": sample_id,
        "profile_name": reference_profile.get("profile_name", "unknown"),
        "severity": severity,
        "drift_detected": severity == "DRIFT",
        "metrics": {
            "max_channel_mean_shift": max_mean_shift,
            "max_channel_std_shift": max_std_shift,
            "luminance_psi": luminance_psi,
            "luminance_hist_l1": hist_l1,
            "sharpness_grad_energy": cur_sharp,
            "sharpness_rel_shift": sharpness_rel_shift,
        },
        "input_dimensions": {"width": stats["width"], "height": stats["height"]},
        "reasons": reasons,
    }


def check_batch_drift(
    samples: Iterable[Image.Image | str | Path],
    reference_profile: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None,
    batch_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare a batch of incoming LR images (aggregated distribution) against the reference profile."""
    items = list(samples)
    if not items:
        raise ValueError("samples cannot be empty for batch drift evaluation.")
    bins = int(reference_profile.get("bins", 16))
    stats_list = [compute_image_stats(s, bins=bins) for s in items]
    mean_arr = np.array([s["channel_mean"] for s in stats_list], dtype=np.float64).mean(axis=0).tolist()
    std_arr = np.array([s["channel_std"] for s in stats_list], dtype=np.float64).mean(axis=0).tolist()
    hist_arr = np.array([s["luminance_hist"] for s in stats_list], dtype=np.float64).mean(axis=0)
    hist_arr = (hist_arr / hist_arr.sum()).tolist()
    sharp_avg = float(np.mean([s["sharpness_grad_energy"] for s in stats_list]))
    agg_stats = {
        "width": int(np.median([s["width"] for s in stats_list])),
        "height": int(np.median([s["height"] for s in stats_list])),
        "channel_mean": mean_arr,
        "channel_std": std_arr,
        "luminance_hist": hist_arr,
        "sharpness_grad_energy": sharp_avg,
    }
    report = check_drift(agg_stats, reference_profile, thresholds=thresholds, sample_id=batch_id or "batch")
    report["batch_size"] = len(items)
    return report


class DriftMonitor:
    """Evaluates incoming LR images against a persisted reference profile and logs JSONL alerts."""

    def __init__(
        self,
        reference_profile_path: str | Path = "results/metrics/reference_drift_profile.json",
        log_path: str | Path = "logs/data_drift.jsonl",
        thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.reference_profile_path = Path(reference_profile_path)
        self.log_path = Path(log_path)
        self.thresholds = {**DEFAULT_DRIFT_THRESHOLDS, **(thresholds or {})}
        self._profile: Optional[Dict[str, Any]] = None

    @property
    def profile(self) -> Dict[str, Any]:
        """Load reference profile lazily from disk."""
        if self._profile is None:
            if not self.reference_profile_path.exists():
                raise FileNotFoundError(f"Reference drift profile not found: {self.reference_profile_path}")
            self._profile = json.loads(self.reference_profile_path.read_text(encoding="utf-8"))
        return self._profile

    def evaluate_image(
        self,
        sample: Image.Image | str | Path | Dict[str, Any],
        sample_id: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Run drift check for one image and optionally append to JSONL log."""
        if sample_id is None and isinstance(sample, (str, Path)):
            sample_id = Path(sample).name
        report = check_drift(sample, self.profile, thresholds=self.thresholds, sample_id=sample_id)
        if persist:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(report) + "\n")
        return report
