"""Standardized MLflow logging and Staging registration for the SRResNet baseline (Person 1)."""

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.mlflow_registry import (
    REGISTERED_MODEL_NAME,
    build_standard_params,
    build_standard_tags,
    compute_sha256,
    log_standardized_run,
    register_and_transition_model,
)


def main() -> None:
    """Log existing SRResNet baseline test metrics and register it as a Staging model version."""
    parser = argparse.ArgumentParser(description="Log SRResNet baseline to MLflow with standardized schema")
    parser.add_argument("--config", default="configs/params_repo_snapshot.yaml")
    parser.add_argument("--full-metrics", default="results/metrics/srresnet_test_metrics_full.json")
    parser.add_argument("--legacy-metrics", default="results/metrics/test_metrics_person1_legacy.json")
    parser.add_argument("--checkpoint", default="checkpoints/srresnet_best.pt")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--stage", default="Staging", choices=["None", "Staging", "Production", "Archived"])
    parser.add_argument(
        "--approve-production",
        action="store_true",
        help="Authorize Production transition only when an incumbent exists and the shared gate passes.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    full_path = Path(args.full_metrics)
    legacy_path = Path(args.legacy_metrics)

    metrics = {}
    if full_path.exists():
        full = json.loads(full_path.read_text(encoding="utf-8"))
        metrics.update(
            {
                "test_psnr": full["psnr"],
                "test_ssim": full["ssim"],
                "test_lpips": full["lpips"],
                "test_fid": full["fid"],
            }
        )
    if legacy_path.exists():
        legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        metrics["legacy_batch_psnr"] = legacy["model"]["psnr"]
        metrics["legacy_batch_ssim"] = legacy["model"]["ssim"]
        metrics["bicubic_legacy_psnr"] = legacy["bicubic"]["psnr"]
        metrics["bicubic_legacy_ssim"] = legacy["bicubic"]["ssim"]

    tags = build_standard_tags(
        model_type="srresnet",
        person="Person 1",
        session_name="srresnet_baseline",
        stage_intent=args.stage,
    )
    params = build_standard_params(
        model_name="SRResNet",
        learning_rate=cfg["train"]["lr"],
        batch_size=cfg["train"]["batch_size"],
        epochs=cfg["train"]["epochs"],
        cfg=cfg,
    )
    artifacts = {}
    if full_path.exists():
        artifacts["metrics"] = full_path

    run_id = log_standardized_run(
        experiment_name="SR_Comparison",
        run_name="srresnet_baseline_p1",
        tags=tags,
        params=params,
        metrics=metrics,
        checkpoint_path=args.checkpoint,
        artifact_paths=artifacts,
        tracking_uri=args.tracking_uri,
    )

    ckpt_path = Path(args.checkpoint)
    reg = register_and_transition_model(
        run_id=run_id,
        model_name=REGISTERED_MODEL_NAME,
        stage=args.stage,
        description="SRResNet x4 baseline (Person 1, epoch 10, PSNR=23.6237 dB, LPIPS=0.5829, FID=220.49)",
        version_tags={
            "model_type": "srresnet",
            "checkpoint_path": args.checkpoint,
            "checkpoint_sha256": compute_sha256(ckpt_path) if ckpt_path.exists() else "",
            "epoch": "10",
            "test_psnr": f"{metrics.get('test_psnr', 0.0):.4f}",
            "test_lpips": f"{metrics.get('test_lpips', 0.0):.4f}",
        },
        tracking_uri=args.tracking_uri,
        archive_existing_versions=False,
        approve_production=args.approve_production,
    )
    print(f"SRResNet logged (run_id={run_id}) and registered as v{reg['version']} ({reg['stage']})")


if __name__ == "__main__":
    main()
