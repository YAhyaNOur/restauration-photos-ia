"""Register existing SRResNet baseline and SRGAN Run 2 results into MLflow without retraining.

Creates a standardized local MLflow tracking database (`mlflow.db`), logs all 20 epochs
of Run 2 history + final test metrics + artifacts, registers both models in the MLflow
Model Registry (`SR_SuperResolution_Generator`), assigns Staging to SRResNet (v1) and
Production to SRGAN Run 2 epoch 18 (v2), and exports `logs/mlflow_registry_export.json`.
"""

import csv
import json
import os
from pathlib import Path
import sys
import warnings

import mlflow
from mlflow.tracking import MlflowClient
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mlflow_registry import (
    REGISTERED_MODEL_NAME,
    build_standard_params,
    build_standard_tags,
    compute_sha256,
    get_tracking_uri,
    log_standardized_run,
    register_and_transition_model,
    resolve_registry_model,
)


def _ensure_experiment(name: str, artifact_root: str | None) -> None:
    if artifact_root and mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=f"{artifact_root.rstrip('/')}/{name}")
    mlflow.set_experiment(name)


def main() -> None:
    """Populate MLflow experiments and Model Registry from existing Run 2 & baseline artifacts."""
    tracking_uri = get_tracking_uri(db_path=PROJECT_ROOT / "mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    artifact_root = os.environ.get("MLFLOW_ARTIFACT_ROOT")
    _ensure_experiment("SR_Comparison", artifact_root)
    _ensure_experiment("SRGAN_SuperResolution", artifact_root)

    srgan_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "srgan_config.yaml").read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "params_repo_snapshot.yaml").read_text(encoding="utf-8"))

    srresnet_metrics = json.loads(
        (PROJECT_ROOT / "results" / "metrics" / "srresnet_test_metrics_full.json").read_text(encoding="utf-8")
    )
    srgan_metrics = json.loads(
        (PROJECT_ROOT / "results" / "metrics" / "srgan_test_metrics.json").read_text(encoding="utf-8")
    )

    # 1. Log SRResNet Baseline (Person 1) with standardized schema -> Staging
    p1_tags = build_standard_tags(
        model_type="srresnet",
        person="Person 1",
        session_name="srresnet_baseline",
        stage_intent="Staging",
    )
    p1_params = build_standard_params(
        model_name="SRResNet",
        learning_rate=base_cfg["train"]["lr"],
        batch_size=base_cfg["train"]["batch_size"],
        epochs=base_cfg["train"]["epochs"],
        cfg=base_cfg,
    )
    p1_metrics = {
        "test_psnr": srresnet_metrics["psnr"],
        "test_ssim": srresnet_metrics["ssim"],
        "test_lpips": srresnet_metrics["lpips"],
        "test_fid": srresnet_metrics["fid"],
    }
    p1_ckpt = PROJECT_ROOT / "checkpoints" / "srresnet_best.pt"
    p1_run_id = log_standardized_run(
        experiment_name="SR_Comparison",
        run_name="srresnet_baseline_p1",
        tags=p1_tags,
        params=p1_params,
        metrics=p1_metrics,
        checkpoint_path=p1_ckpt,
        artifact_paths={"metrics": PROJECT_ROOT / "results" / "metrics" / "srresnet_test_metrics_full.json"},
        tracking_uri=tracking_uri,
    )
    v1_info = register_and_transition_model(
        run_id=p1_run_id,
        model_name=REGISTERED_MODEL_NAME,
        stage="Staging",
        description="SRResNet baseline (Person 1, epoch 10) evaluated under unified protocol.",
        version_tags={
            "model_type": "srresnet",
            "checkpoint_path": "checkpoints/srresnet_best.pt",
            "checkpoint_sha256": compute_sha256(p1_ckpt) if p1_ckpt.exists() else "",
            "epoch": "10",
            "test_psnr": f"{srresnet_metrics['psnr']:.4f}",
            "test_lpips": f"{srresnet_metrics['lpips']:.4f}",
        },
        tracking_uri=tracking_uri,
        archive_existing_versions=False,
    )

    # 2. Log SRGAN Run 2 full 20-epoch history into SRGAN_SuperResolution
    mlflow.set_experiment("SRGAN_SuperResolution")
    p2_tags = build_standard_tags(
        model_type="srgan",
        person="Person 2",
        session_name="srgan_x4_run2",
        stage_intent="Production",
    )
    p2_params = build_standard_params(
        model_name="SRGAN",
        learning_rate=srgan_cfg["srgan"]["generator_lr"],
        batch_size=srgan_cfg["srgan"]["batch_size"],
        epochs=srgan_cfg["srgan"]["epochs"],
        cfg=srgan_cfg,
        extra_params={
            "generator_lr": srgan_cfg["srgan"]["generator_lr"],
            "discriminator_lr": srgan_cfg["srgan"]["discriminator_lr"],
            "content_loss_weight": srgan_cfg["srgan"]["content_loss_weight"],
            "adversarial_loss_weight": srgan_cfg["srgan"]["adversarial_loss_weight"],
            "pixel_loss_weight": srgan_cfg["srgan"]["pixel_loss_weight"],
            "warmup_epochs": srgan_cfg["srgan"]["warmup_epochs"],
            "select_metric": srgan_cfg["srgan"]["select_metric"],
            "best_epoch": 18,
        },
    )

    history_path = PROJECT_ROOT / "results" / "metrics" / "training_history.csv"
    with mlflow.start_run(run_name="srgan_x4_run2_backfill") as train_run:
        mlflow.set_tags(p2_tags)
        mlflow.log_params(p2_params)
        with history_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ep = int(row["epoch"])
                step_metrics = {k: float(v) for k, v in row.items() if k != "epoch"}
                mlflow.log_metrics(step_metrics, step=ep)
        mlflow.log_metric("best_val_lpips", 0.45118958904192996, step=18)
        mlflow.log_metric("training_duration_seconds", 6938.317430496216)
        mlflow.log_artifact(str(PROJECT_ROOT / "configs" / "srgan_config.yaml"), artifact_path="config")
        if (PROJECT_ROOT / "results" / "plots").exists():
            mlflow.log_artifacts(str(PROJECT_ROOT / "results" / "plots"), artifact_path="plots")
        train_run_id = train_run.info.run_id

    # 3. Log SRGAN Run 2 final comparison run -> Production
    p2_ckpt = PROJECT_ROOT / "checkpoints" / "srgan_generator_best.pt"
    p2_metrics = {
        "test_psnr": srgan_metrics["psnr"],
        "test_ssim": srgan_metrics["ssim"],
        "test_lpips": srgan_metrics["lpips"],
        "test_fid": srgan_metrics["fid"],
        "best_val_lpips": 0.45118958904192996,
    }
    p2_run_id = log_standardized_run(
        experiment_name="SR_Comparison",
        run_name="srgan_p2_run2",
        tags=p2_tags,
        params=p2_params,
        metrics=p2_metrics,
        checkpoint_path=p2_ckpt,
        artifact_paths={
            "config": PROJECT_ROOT / "configs" / "srgan_config.yaml",
            "metrics": PROJECT_ROOT / "results" / "metrics" / "comparison_report.json",
        },
        tracking_uri=tracking_uri,
    )
    v2_info = register_and_transition_model(
        run_id=p2_run_id,
        model_name=REGISTERED_MODEL_NAME,
        stage="Production",
        description="SRGAN Run 2 best generator (epoch 18, lowest val_lpips=0.4512).",
        version_tags={
            "model_type": "srgan",
            "session_name": "srgan_x4_run2",
            "checkpoint_path": "checkpoints/srgan_generator_best.pt",
            "checkpoint_sha256": compute_sha256(p2_ckpt) if p2_ckpt.exists() else "",
            "best_epoch": "18",
            "test_psnr": f"{srgan_metrics['psnr']:.4f}",
            "test_ssim": f"{srgan_metrics['ssim']:.4f}",
            "test_lpips": f"{srgan_metrics['lpips']:.4f}",
            "test_fid": f"{srgan_metrics['fid']:.2f}",
        },
        tracking_uri=tracking_uri,
        archive_existing_versions=False,
    )

    resolved_prod = resolve_registry_model(
        model_name=REGISTERED_MODEL_NAME,
        stage_or_alias="Production",
        tracking_uri=tracking_uri,
    )
    resolved_staging = resolve_registry_model(
        model_name=REGISTERED_MODEL_NAME,
        stage_or_alias="Staging",
        tracking_uri=tracking_uri,
    )

    # Update configs/production_model.json with registered MLflow metadata
    prod_cfg_path = PROJECT_ROOT / "configs" / "production_model.json"
    prod_cfg = json.loads(prod_cfg_path.read_text(encoding="utf-8"))
    prod_cfg["mlflow_version"] = v2_info["version"]
    prod_cfg["mlflow_run_id"] = p2_run_id
    prod_cfg_path.write_text(json.dumps(prod_cfg, indent=2), encoding="utf-8")

    client = MlflowClient(tracking_uri=tracking_uri)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")

    export = {
        "tracking_uri": "sqlite:///mlflow.db",
        "registered_model_name": REGISTERED_MODEL_NAME,
        "experiments": ["SR_Comparison", "SRGAN_SuperResolution"],
        "training_backfill_run_id": train_run_id,
        "versions": [
            {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "aliases": list(getattr(v, "aliases", []) or []),
                "tags": dict(v.tags or {}),
            }
            for v in sorted(versions, key=lambda item: int(item.version))
        ],
        "resolved_staging": resolved_staging,
        "resolved_production": resolved_prod,
        "v1_registration": v1_info,
        "v2_registration": v2_info,
    }
    out_path = PROJECT_ROOT / "logs" / "mlflow_registry_export.json"
    out_path.write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(f"MLflow registry populated and exported to {out_path}")


if __name__ == "__main__":
    main()
