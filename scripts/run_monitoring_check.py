"""Build the reference LR data-drift profile and verify monitoring components without model inference."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.model_provider import get_model_provider
from src.monitoring.data_drift import build_reference_profile, check_batch_drift, check_drift
from src.monitoring.latency import InferenceMonitor


def main() -> None:
    """Create DIV2K reference drift profile from existing LR images and validate monitors."""
    lr_patches = sorted((PROJECT_ROOT / "results" / "images" / "lr").glob("*.png"))
    lr_full = sorted((PROJECT_ROOT / "results" / "images" / "full_images").glob("*_LR.png"))
    reference_images = lr_patches + lr_full

    profile_path = PROJECT_ROOT / "results" / "metrics" / "reference_drift_profile.json"
    profile = build_reference_profile(
        reference_images,
        output_path=profile_path,
        profile_name="DIV2K_Valid_LR_Saved_Samples",
    )

    batch_check = check_batch_drift(lr_patches, profile, batch_id="saved_val_lr_patches_batch")
    in_dist_checks = [check_drift(p, profile, sample_id=p.name) for p in lr_patches]

    # Synthetic shifted test image (in-memory only) to demonstrate drift detection behavior
    shifted_arr = np.full((64, 64, 3), 245, dtype=np.uint8)
    shifted_img = Image.fromarray(shifted_arr, mode="RGB")
    synthetic_drift_check = check_drift(shifted_img, profile, sample_id="synthetic_overexposed_check")

    # Lightweight latency monitor check (recording synthetic timing metadata, NOT running CPU model inference)
    monitor = InferenceMonitor(log_path=PROJECT_ROOT / "logs" / "inference_latency_check.jsonl")
    monitor.record(latency_ms=142.5, input_size=(64, 64), device="cuda_ref", image_id="sample_telemetry_check", persist=False)
    latency_summary = monitor.summary()

    provider = get_model_provider()
    api_health = provider.health_payload()

    report = {
        "note": (
            "Monitoring verification executed without CPU model inference. "
            "Reference drift profile uses existing saved LR images in results/images/."
        ),
        "reference_profile_path": "results/metrics/reference_drift_profile.json",
        "n_reference_images": profile["n_reference_images"],
        "batch_drift_check": {
            "batch_id": batch_check["sample_id"],
            "batch_size": batch_check["batch_size"],
            "severity": batch_check["severity"],
            "drift_detected": batch_check["drift_detected"],
            "luminance_psi": round(batch_check["metrics"]["luminance_psi"], 4),
            "max_channel_mean_shift": round(batch_check["metrics"]["max_channel_mean_shift"], 4),
        },
        "single_patch_checks_note": "Single 64x64 crops vary strongly by scene content; batch drift is the primary distribution signal.",
        "in_distribution_lr_checks": [
            {
                "sample_id": c["sample_id"],
                "severity": c["severity"],
                "drift_detected": c["drift_detected"],
                "luminance_psi": round(c["metrics"]["luminance_psi"], 4),
                "max_channel_mean_shift": round(c["metrics"]["max_channel_mean_shift"], 4),
            }
            for c in in_dist_checks
        ],
        "synthetic_drift_detector_validation": {
            "sample_id": synthetic_drift_check["sample_id"],
            "severity": synthetic_drift_check["severity"],
            "drift_detected": synthetic_drift_check["drift_detected"],
            "reasons": synthetic_drift_check["reasons"],
        },
        "latency_monitor_summary_check": latency_summary,
        "api_production_provider_health": api_health,
    }
    out_path = PROJECT_ROOT / "logs" / "monitoring_demo_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Monitoring report written to {out_path}")


if __name__ == "__main__":
    main()
