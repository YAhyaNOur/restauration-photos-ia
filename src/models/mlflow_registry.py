"""Standardized MLflow logging and Model Registry utilities for Person 2 (SRGAN & MLOps).

Standardizes tags, parameters, metrics, and artifacts across all runs
(SRResNet baseline and SRGAN runs) and manages Model Registry transitions
(Staging -> Production) using both MLflow stages and MLflow 2.9+/3.x aliases.
"""

from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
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
    approve_production: bool = False,
    max_psnr_drop: float = 1.5,
) -> Dict[str, Any]:
    """Register a run artifact; Production requires the shared gate and explicit approval."""
    if stage not in ("None", "Staging", "Production", "Archived"):
        raise ValueError(f"Unsupported MLflow registry stage: {stage!r}")

    uri = get_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)

    if stage == "Production":
        incumbent = resolve_registry_model(
            model_name=model_name,
            stage_or_alias="Production",
            tracking_uri=uri,
        )
        incumbent_run = client.get_run(incumbent["run_id"]) if incumbent else None
        candidate_run = client.get_run(run_id)
        approved, reasons, _ = evaluate_promotion_gate(
            staging_metrics=candidate_run.data.metrics,
            production_metrics=incumbent_run.data.metrics if incumbent_run else None,
            max_psnr_drop=max_psnr_drop,
        )
        if not approved:
            raise ValueError("Production promotion gate rejected candidate: " + "; ".join(reasons))
        if not approve_production:
            raise ValueError(
                "Production gate passed, but explicit approval is required; "
                "pass approve_production=True after reviewing the candidate."
            )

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


def evaluate_promotion_gate(
    staging_metrics: Dict[str, float],
    production_metrics: Optional[Dict[str, float]],
    max_psnr_drop: float = 1.0,
    max_ssim_drop: float = 0.06,
) -> Tuple[bool, List[str], Dict[str, Optional[float]]]:
    """
    Perceptual-first promotion policy.
    Prioritizes LPIPS and FID while preserving
    acceptable PSNR and SSIM quality.
    """

    if not production_metrics:
        return False, ["No Production incumbent is available; " "explicit bootstrap approval is required."], {}

    def get_metric(metrics, key):
        try:
            value = float(metrics[key])
            return value if math.isfinite(value) else None
        except (KeyError, TypeError, ValueError):
            return None

    staging = {key: get_metric(staging_metrics, key) for key in ("test_lpips", "test_fid", "test_psnr", "test_ssim")}

    production = {
        key: get_metric(production_metrics, key) for key in ("test_lpips", "test_fid", "test_psnr", "test_ssim")
    }

    missing = [key for key in staging if staging[key] is None or production[key] is None]

    if missing:
        return False, ["Promotion blocked: missing or non-finite metrics: " + ", ".join(missing)], {}

    try:
        max_psnr_drop = float(max_psnr_drop)
        max_ssim_drop = float(max_ssim_drop)
    except (TypeError, ValueError):
        return False, ["Invalid quality thresholds."], {}

    if not math.isfinite(max_psnr_drop) or not math.isfinite(max_ssim_drop) or max_psnr_drop < 0 or max_ssim_drop < 0:
        return False, ["Invalid quality thresholds."], {}

    deltas = {
        "psnr_delta": staging["test_psnr"] - production["test_psnr"],
        "ssim_delta": staging["test_ssim"] - production["test_ssim"],
        "lpips_delta": staging["test_lpips"] - production["test_lpips"],
        "fid_delta": staging["test_fid"] - production["test_fid"],
    }

    checks = {
        "LPIPS_perceptual": deltas["lpips_delta"] < 0,
        "FID_perceptual": deltas["fid_delta"] < 0,
        "PSNR_guard": deltas["psnr_delta"] >= -max_psnr_drop,
        "SSIM_guard": deltas["ssim_delta"] >= -max_ssim_drop,
    }

    reasons = [f"{name}: {'PASS' if passed else 'FAIL'}" for name, passed in checks.items()]

    reasons.append(
        "Promotion policy: perceptual quality has priority " "(LPIPS and FID), with PSNR and SSIM safeguards."
    )

    return all(checks.values()), reasons, deltas


def promote_existing_version_to_production(
    version: str = "2",
    baseline_version: str = "1",
    approve_production: bool = False,
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
) -> Dict[str, Any]:
    """
    Promote an already registered Staging version to Production.
    Compare against the approved baseline without creating a new version.
    Explicit approval is mandatory.
    """
    if not approve_production:
        raise ValueError("Explicit approval required: pass approve_production=True.")

    uri = get_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)

    candidate = client.get_model_version(name=model_name, version=str(version))
    baseline = client.get_model_version(name=model_name, version=str(baseline_version))

    if candidate.current_stage != "Staging":
        raise ValueError(f"Candidate v{version} must be in Staging; " f"current stage: {candidate.current_stage}")

    if candidate.run_id == baseline.run_id:
        raise ValueError("Candidate and baseline must be different runs.")

    candidate_run = client.get_run(candidate.run_id)
    baseline_run = client.get_run(baseline.run_id)

    approved, reasons, deltas = evaluate_promotion_gate(
        staging_metrics=candidate_run.data.metrics,
        production_metrics=baseline_run.data.metrics,
    )

    if not approved:
        raise ValueError("Promotion gate failed: " + "; ".join(reasons))

    # Promote the existing version; do not create another model version.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage="Production",
            archive_existing_versions=True,
        )

    client.set_registered_model_alias(
        name=model_name,
        alias="production",
        version=str(version),
    )

    return {
        "model_name": model_name,
        "version": str(version),
        "stage": "Production",
        "alias": "production",
        "run_id": candidate.run_id,
        "baseline_version": str(baseline_version),
        "gate_approved": approved,
        "reasons": reasons,
        "deltas": deltas,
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
