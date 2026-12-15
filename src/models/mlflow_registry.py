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
    max_psnr_drop: float = 1.5,
) -> Tuple[bool, List[str], Dict[str, Optional[float]]]:
    """Apply the shared LPIPS/FID/PSNR guard without modifying MLflow state."""
    if not production_metrics:
        return False, ["No Production incumbent is available; automatic bootstrap is blocked."], {}

    try:
        max_psnr_drop = float(max_psnr_drop)
    except (TypeError, ValueError):
        return False, ["Invalid PSNR drop guard; expected a finite non-negative value."], {}
    if not math.isfinite(max_psnr_drop) or max_psnr_drop < 0:
        return False, ["Invalid PSNR drop guard; expected a finite non-negative value."], {}

    def finite_metric(metrics: Dict[str, float], key: str) -> Optional[float]:
        value = metrics.get(key)
        if value is None:
            return None
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return None
        return numeric_value if math.isfinite(numeric_value) else None

    st_lpips = finite_metric(staging_metrics, "test_lpips")
    pr_lpips = finite_metric(production_metrics, "test_lpips")
    st_fid = finite_metric(staging_metrics, "test_fid")
    pr_fid = finite_metric(production_metrics, "test_fid")
    st_psnr = finite_metric(staging_metrics, "test_psnr")
    pr_psnr = finite_metric(production_metrics, "test_psnr")
    deltas = {
        "psnr_delta": (st_psnr - pr_psnr) if st_psnr is not None and pr_psnr is not None else None,
        "lpips_delta": (st_lpips - pr_lpips) if st_lpips is not None and pr_lpips is not None else None,
        "fid_delta": (st_fid - pr_fid) if st_fid is not None and pr_fid is not None else None,
    }

    reasons: List[str] = []
    checks = {
        "LPIPS": st_lpips is not None and pr_lpips is not None,
        "FID": st_fid is not None and pr_fid is not None,
        "PSNR": st_psnr is not None and pr_psnr is not None,
    }
    missing = [name for name, available in checks.items() if not available]
    if missing:
        reasons.append("Promotion blocked: missing or non-finite metrics for " + ", ".join(missing))

    lpips_ok = checks["LPIPS"] and st_lpips < pr_lpips
    fid_ok = checks["FID"] and st_fid < pr_fid
    psnr_ok = checks["PSNR"] and deltas["psnr_delta"] >= -max_psnr_drop
    reasons.extend(
        [
            (
                f"LPIPS improved: {pr_lpips:.4f} -> {st_lpips:.4f}"
                if lpips_ok
                else f"LPIPS did not improve: prod={pr_lpips}, staging={st_lpips}"
            ),
            (
                f"FID improved: {pr_fid:.2f} -> {st_fid:.2f}"
                if fid_ok
                else f"FID did not improve: prod={pr_fid}, staging={st_fid}"
            ),
            (
                f"PSNR drop within guard ({deltas['psnr_delta']:+.2f} dB >= -{max_psnr_drop:.2f} dB)"
                if psnr_ok
                else f"PSNR drop exceeds guard ({deltas['psnr_delta']} dB < -{max_psnr_drop:.2f} dB)"
            ),
        ]
    )
    return bool(lpips_ok and fid_ok and psnr_ok), reasons, deltas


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
