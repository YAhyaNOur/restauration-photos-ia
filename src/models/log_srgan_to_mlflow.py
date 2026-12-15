"""Standardized MLflow logging and Production promotion for Person 2 SRGAN Run 2."""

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
    """Log verified Run 2 SRGAN test results and promote best generator (epoch 18) to Production."""
    parser = argparse.ArgumentParser(description="Log SRGAN Run 2 and optionally request guarded Production promotion")
    parser.add_argument("--config", default="configs/srgan_config.yaml")
    parser.add_argument("--srgan-metrics", default="results/metrics/srgan_test_metrics.json")
    parser.add_argument("--comparison", default="results/metrics/comparison_report.json")
    parser.add_argument("--checkpoint", default="checkpoints/srgan_generator_best.pt")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--stage", default="Staging", choices=["None", "Staging", "Production", "Archived"])
    parser.add_argument(
        "--approve-production",
        action="store_true",
        help="Authorize Production transition only when an incumbent exists and the shared gate passes.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    srgan = json.loads(Path(args.srgan_metrics).read_text(encoding="utf-8"))
    srgan_cfg = cfg["srgan"]

    tags = build_standard_tags(
        model_type="srgan",
        person="Person 2",
        session_name="srgan_x4_run2",
        stage_intent=args.stage,
    )
    params = build_standard_params(
        model_name="SRGAN",
        learning_rate=srgan_cfg["generator_lr"],
        batch_size=srgan_cfg.get("batch_size", cfg["train"]["batch_size"]),
        epochs=srgan_cfg.get("epochs", 20),
        cfg=cfg,
        extra_params={
            "generator_lr": srgan_cfg["generator_lr"],
            "discriminator_lr": srgan_cfg["discriminator_lr"],
            "content_loss_weight": srgan_cfg["content_loss_weight"],
            "adversarial_loss_weight": srgan_cfg["adversarial_loss_weight"],
            "pixel_loss_weight": srgan_cfg.get("pixel_loss_weight", 0.01),
            "warmup_epochs": srgan_cfg.get("warmup_epochs", 5),
            "select_metric": srgan_cfg.get("select_metric", "val_lpips"),
            "best_epoch": 18,
        },
    )
    metrics = {
        "test_psnr": srgan["psnr"],
        "test_ssim": srgan["ssim"],
        "test_lpips": srgan["lpips"],
        "test_fid": srgan["fid"],
        "best_val_lpips": 0.45118958904192996,
        "best_val_psnr": 20.375101937495252,
        "best_val_ssim": 0.5026888113755447,
    }
    artifacts = {
        "config": args.config,
        "metrics": args.srgan_metrics,
    }
    if Path(args.comparison).exists():
        artifacts["comparison"] = args.comparison

    run_id = log_standardized_run(
        experiment_name="SR_Comparison",
        run_name="srgan_p2_run2",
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
        description=(
            "SRGAN x4 Run 2 best generator (epoch 18 selected by lowest val_lpips=0.4512; "
            "test PSNR=22.9733 dB, SSIM=0.5396, LPIPS=0.4332, FID=194.17)"
        ),
        version_tags={
            "model_type": "srgan",
            "session_name": "srgan_x4_run2",
            "checkpoint_path": args.checkpoint,
            "checkpoint_sha256": compute_sha256(ckpt_path) if ckpt_path.exists() else "",
            "best_epoch": "18",
            "test_psnr": f"{srgan['psnr']:.4f}",
            "test_ssim": f"{srgan['ssim']:.4f}",
            "test_lpips": f"{srgan['lpips']:.4f}",
            "test_fid": f"{srgan['fid']:.2f}",
        },
        tracking_uri=args.tracking_uri,
        archive_existing_versions=True,
        approve_production=args.approve_production,
    )
    print(f"SRGAN logged (run_id={run_id}) and registered as v{reg['version']} ({reg['stage']})")


if __name__ == "__main__":
    main()
