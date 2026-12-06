"""Standardized MLflow logging and Model Registry utilities for Person 2 (SRGAN & MLOps).

Standardizes tags, parameters, metrics, and artifacts across all runs
(SRResNet baseline and SRGAN runs) and manages Model Registry transitions
(Staging -> Production) using both MLflow stages and MLflow 2.9+/3.x aliases.
"""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Optional
import warnings

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

REGISTERED_MODEL_NAME = "SR_SuperResolution_Generator"

STANDARD_PARAM_KEYS = (
    "model_name",
    "learning_rate",
    "batch_size",
    "epochs",
    "scale",
    "num_blocks",
    "num_features",
    "seed",
)

STANDARD_METRIC_KEYS = (
    "test_psnr",
    "test_ssim",
    "test_lpips",
    "test_fid",
)


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_tracking_uri(tracking_uri: Optional[str] = None, db_path: str | Path = "mlflow.db") -> str:
    """Resolve MLflow tracking URI from argument, environment, or local SQLite store."""
    if tracking_uri:
        return tracking_uri
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    resolved = Path(db_path).resolve().as_posix()
    return f"sqlite:///{resolved}"


def build_standard_tags(
    model_type: str,
    person: str,
    session_name: str,
    stage_intent: str = "Staging",
    dataset: str = "DIV2K",
    git_commit: str = "d192e134ba0f13564ee14529d65a847f41c51a34",
) -> Dict[str, str]:
    """Build standardized MLflow run tags shared across all Person 1 and Person 2 runs."""
    return {
        "schema_version": "1.0",
        "project": "restauration-photos-ia",
        "task": "super-resolution-x4",
        "dataset": dataset,
        "model_type": model_type,
        "person": person,
        "session_name": session_name,
        "stage_intent": stage_intent,
        "git_commit": git_commit,
    }


def build_standard_params(
    model_name: str,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    cfg: Dict[str, Any],
    extra_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build standardized MLflow run parameters shared by baseline and SRGAN runs."""
    params: Dict[str, Any] = {
        "model_name": model_name,
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "scale": int(cfg["degrade"]["scale"]),
        "num_blocks": int(cfg["model"]["num_blocks"]),
        "num_features": int(cfg["model"]["num_features"]),
        "seed": int(cfg["train"]["seed"]),
        "patch_size_lr": int(cfg["data"]["patch_size_lr"]),
        "patch_size_hr": int(cfg["data"]["patch_size_hr"]),
    }
    if extra_params:
        params.update(extra_params)
    return params


def log_standardized_run(
    experiment_name: str,
    run_name: str,
    tags: Dict[str, str],
    params: Dict[str, Any],
    metrics: Dict[str, float],
    checkpoint_path: Optional[str | Path] = None,
    artifact_paths: Optional[Dict[str, str | Path]] = None,
    tracking_uri: Optional[str] = None,
) -> str:
    """Log a complete, schema-compliant MLflow run and return its run_id."""
    uri = get_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = Path(checkpoint_path)
            mlflow.log_artifact(str(ckpt), artifact_path="models")
            mlflow.set_tag("checkpoint_filename", ckpt.name)
            mlflow.set_tag("checkpoint_sha256", compute_sha256(ckpt))

        if artifact_paths:
            for artifact_subdir, path in artifact_paths.items():
                p = Path(path)
                if p.exists():
                    if p.is_dir():
                        mlflow.log_artifacts(str(p), artifact_path=artifact_subdir)
                    else:
                        mlflow.log_artifact(str(p), artifact_path=artifact_subdir)

        return run.info.run_id


def register_and_transition_model(
    run_id: str,
    artifact_subpath: str = "models",
    model_name: str = REGISTERED_MODEL_NAME,
    stage: str = "Staging",
    description: Optional[str] = None,
    version_tags: Optional[Dict[str, str]] = None,
    tracking_uri: Optional[str] = None,
    archive_existing_versions: bool = True,
) -> Dict[str, Any]:
    """Register a run's model artifact in MLflow Model Registry and assign stage + alias."""
    if stage not in ("None", "Staging", "Production", "Archived"):
        raise ValueError(f"Unsupported MLflow registry stage: {stage!r}")

    uri = get_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)

    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(
            name=model_name,
            description="x4 Super-Resolution generator checkpoints (SRResNet baseline and SRGAN).",
        )

    source_uri = f"runs:/{run_id}/{artifact_subpath}"
    mv = client.create_model_version(
        name=model_name,
        source=source_uri,
        run_id=run_id,
        description=description,
        tags=version_tags or {},
    )

    if stage != "None":
        alias = stage.lower()
        client.set_registered_model_alias(name=model_name, alias=alias, version=mv.version)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            client.transition_model_version_stage(
                name=model_name,
                version=mv.version,
                stage=stage,
                archive_existing_versions=archive_existing_versions,
            )

    refreshed = client.get_model_version(name=model_name, version=mv.version)
    return {
        "model_name": model_name,
        "version": str(refreshed.version),
        "stage": refreshed.current_stage,
        "alias": stage.lower() if stage != "None" else None,
        "run_id": run_id,
        "source": refreshed.source,
        "tags": dict(refreshed.tags or {}),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }


def resolve_registry_model(
    model_name: str = REGISTERED_MODEL_NAME,
    stage_or_alias: str = "Production",
    tracking_uri: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Query MLflow Model Registry for the active version at a given alias or stage."""
    uri = get_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)
    alias = stage_or_alias.lower()

    try:
        mv = client.get_model_version_by_alias(name=model_name, alias=alias)
    except MlflowException:
        try:
            versions = client.get_latest_versions(name=model_name, stages=[stage_or_alias])
            mv = versions[0] if versions else None
        except MlflowException:
            mv = None

    if mv is None:
        return None

    return {
        "model_name": model_name,
        "version": str(mv.version),
        "stage": mv.current_stage,
        "alias": alias,
        "run_id": mv.run_id,
        "source": mv.source,
        "tags": dict(mv.tags or {}),
    }
