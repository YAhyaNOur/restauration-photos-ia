"""Enregistre les résultats SRGAN dans l'expérience MLflow standardisée SR_Comparison
pour comparaison côte à côte avec le baseline SRResNet.

Ce script ne retraine rien : il lit les métriques et le checkpoint existants.
"""

import json
import sys
from pathlib import Path

import mlflow
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.mlops.mlflow_standard import (  # noqa: E402
    STANDARD_EXPERIMENT,
    build_standard_params,
    build_standard_tags,
    build_standard_test_metrics,
    configure_mlflow,
    validate_run_standard,
)


def main():
    config_path = "params.yaml"
    srgan_metrics_path = "metrics/srgan_test_metrics.json"
    comparison_path = "metrics/comparison_report.json"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    with open(srgan_metrics_path, "r", encoding="utf-8") as f:
        srgan = json.load(f)

    tags = build_standard_tags("srgan", "SRGAN", "person2", "pretrained_checkpoint")
    params = build_standard_params(cfg, "SRGAN", model_family="srgan")
    metrics = build_standard_test_metrics(
        srgan["psnr"],
        srgan["ssim"],
        srgan.get("lpips"),
        srgan.get("fid"),
    )
    validate_run_standard(tags, params, metrics)

    configure_mlflow()
    mlflow.set_experiment(STANDARD_EXPERIMENT)

    with mlflow.start_run(run_name="srgan_p2"):
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        checkpoint_path = Path("checkpoints/srgan_generator_best.pt")
        if checkpoint_path.exists():
            mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")

        mlflow.log_artifact(srgan_metrics_path, artifact_path="metrics")
        if Path(comparison_path).exists():
            mlflow.log_artifact(comparison_path, artifact_path="metrics")

        print(f"SRGAN enregistré dans MLflow (experiment: {STANDARD_EXPERIMENT})")
        print(f"  Test PSNR: {srgan['psnr']:.4f} dB")
        print(f"  Test SSIM: {srgan['ssim']:.4f}")
        print(f"  Test LPIPS: {srgan['lpips']:.4f}")
        print(f"  Test FID: {srgan['fid']:.4f}")


if __name__ == "__main__":
    main()
