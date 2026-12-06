"""Enregistre les résultats du baseline SRResNet (Person 1) dans MLflow
selon le schéma standardisé du projet (pour comparaison côte à côte avec SRGAN).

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
    metrics_path = "metrics/test_metrics.json"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    with open(metrics_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    full_path = Path("metrics/srresnet_test_metrics_full.json")
    full = json.loads(full_path.read_text(encoding="utf-8")) if full_path.exists() else {}

    psnr = full.get("psnr", baseline["model"]["psnr"])
    ssim = full.get("ssim", baseline["model"]["ssim"])
    lpips_val = full.get("lpips")
    fid_val = full.get("fid")

    tags = build_standard_tags("srresnet", "SRResNet", "person1", "pretrained_checkpoint")
    params = build_standard_params(cfg, "SRResNet", model_family="srresnet")
    extra_metrics = {
        "bicubic_psnr": baseline["bicubic"]["psnr"],
        "bicubic_ssim": baseline["bicubic"]["ssim"],
    }
    metrics = build_standard_test_metrics(psnr, ssim, lpips_val, fid_val, extra=extra_metrics)
    validate_run_standard(tags, params, metrics, require_perceptual=(lpips_val is not None))

    configure_mlflow()
    mlflow.set_experiment(STANDARD_EXPERIMENT)

    with mlflow.start_run(run_name="srresnet_baseline_p1"):
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        if full_path.exists():
            mlflow.log_artifact(str(full_path), artifact_path="metrics")

        checkpoint_path = Path("checkpoints/srresnet_best.pt")
        if checkpoint_path.exists():
            mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")

        mlflow.log_artifact(metrics_path, artifact_path="metrics")

        print(f"Baseline SRResNet enregistré dans MLflow (experiment: {STANDARD_EXPERIMENT})")
        print(f"  Test PSNR: {psnr:.4f} dB | SSIM: {ssim:.4f} | LPIPS: {lpips_val} | FID: {fid_val}")


if __name__ == "__main__":
    main()
