"""Standardized MLflow logging schema and client helpers for all project runs."""

import inspect
import os
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
from mlflow.tracking import MlflowClient

from src.mlops.paths import ROOT_DIR

SCHEMA_VERSION = "1.0"
STANDARD_EXPERIMENT = "SR_Comparison"
DEFAULT_TRACKING_FILENAME = "mlflow.db"

REQUIRED_TAGS = ("project", "task", "dataset", "model_family", "model_name", "author", "schema_version")
REQUIRED_PARAMS = (
    "model_name",
    "scale",
    "num_channels",
    "num_features",
    "num_blocks",
    "learning_rate",
    "batch_size",
    "epochs",
    "seed",
)
REQUIRED_TEST_METRICS = ("test_psnr", "test_ssim", "test_lpips", "test_fid")


def get_tracking_uri(tracking_uri: Optional[str] = None, root: Optional[Path] = None) -> str:
    """Return configured MLflow tracking/registry SQLite URI."""
    if tracking_uri:
        return tracking_uri
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    base = root or ROOT_DIR
    db_path = (base / DEFAULT_TRACKING_FILENAME).resolve()
    return f"sqlite:///{db_path.as_posix()}"


def configure_mlflow(tracking_uri: Optional[str] = None, root: Optional[Path] = None) -> MlflowClient:
    """Configure both MLflow tracking and registry URIs and return an MlflowClient."""
    uri = get_tracking_uri(tracking_uri=tracking_uri, root=root)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri)


def build_standard_tags(
    model_family: str,
    model_name: str,
    author: str,
    run_source: str = "evaluation",
    git_commit: Optional[str] = None,
    extra: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build standardized tags required across every project run."""
    tags = {
        "project": "restauration-photos-ia",
        "task": "super-resolution-x4",
        "dataset": "DIV2K",
        "model_family": model_family,
        "model_name": model_name,
        "author": author,
        "run_source": run_source,
        "schema_version": SCHEMA_VERSION,
    }
    if git_commit:
        tags["git_commit"] = str(git_commit)
    if extra:
        for k, v in extra.items():
            if v is not None and str(v) != "":
                tags[str(k)] = str(v)
    return tags


def build_standard_params(
    cfg: Dict[str, Any],
    model_name: str,
    model_family: str = "srgan",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a uniform parameter dictionary shared by Bicubic, SRResNet, and SRGAN runs."""
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    degrade_cfg = cfg.get("degrade", {})
    srgan_cfg = cfg.get("srgan", {})

    if model_family == "srgan":
        learning_rate = srgan_cfg.get("generator_lr", train_cfg.get("lr", 0.0))
        batch_size = srgan_cfg.get("batch_size", train_cfg.get("batch_size", 0))
        epochs = srgan_cfg.get("epochs", train_cfg.get("epochs", 0))
    elif model_family == "srresnet":
        learning_rate = train_cfg.get("lr", 0.0)
        batch_size = train_cfg.get("batch_size", 0)
        epochs = train_cfg.get("epochs", 0)
    else:
        learning_rate = 0.0
        batch_size = 0
        epochs = 0

    params: Dict[str, Any] = {
        "model_name": model_name,
        "scale": degrade_cfg.get("scale", model_cfg.get("scale", 4)),
        "num_channels": model_cfg.get("num_channels", 3),
        "num_features": model_cfg.get("num_features", 64) if model_family != "bicubic" else 0,
        "num_blocks": model_cfg.get("num_blocks", 16) if model_family != "bicubic" else 0,
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "seed": int(train_cfg.get("seed", 42)),
        "repeat": int(train_cfg.get("repeat", 1)) if model_family != "bicubic" else 0,
        "degrade_blur": degrade_cfg.get("blur", 2.0),
        "degrade_noise": degrade_cfg.get("noise", 15),
        "degrade_jpeg": degrade_cfg.get("jpeg", 30),
    }

    if model_family == "srgan":
        sched = srgan_cfg.get("scheduler", {})
        params.update(
            {
                "generator_lr": float(srgan_cfg.get("generator_lr", learning_rate)),
                "discriminator_lr": float(srgan_cfg.get("discriminator_lr", 0.0)),
                "content_loss_weight": float(srgan_cfg.get("content_loss_weight", 0.006)),
                "adversarial_loss_weight": float(srgan_cfg.get("adversarial_loss_weight", 0.001)),
                "pixel_loss_weight": float(srgan_cfg.get("pixel_loss_weight", 0.1)),
                "warmup_epochs": int(srgan_cfg.get("warmup_epochs", 0)),
                "select_metric": str(srgan_cfg.get("select_metric", "val_lpips")),
                "scheduler_enabled": bool(sched.get("enabled", False)),
                "scheduler_step_size": int(sched.get("step_size", 0)),
                "scheduler_gamma": float(sched.get("gamma", 1.0)),
            }
        )

    if extra:
        for k, v in extra.items():
            if v is not None:
                params[k] = v

    return params


def build_standard_test_metrics(
    psnr: float,
    ssim: float,
    lpips: Optional[float] = None,
    fid: Optional[float] = None,
    extra: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Build standardized test evaluation metric dictionary."""
    metrics: Dict[str, float] = {
        "test_psnr": float(psnr),
        "test_ssim": float(ssim),
    }
    if lpips is not None:
        metrics["test_lpips"] = float(lpips)
    if fid is not None:
        metrics["test_fid"] = float(fid)
    if extra:
        for k, v in extra.items():
            if v is not None:
                metrics[k] = float(v)
    return metrics


def validate_run_standard(
    tags: Dict[str, str],
    params: Dict[str, Any],
    metrics: Dict[str, float],
    require_perceptual: bool = True,
) -> None:
    """Validate that tags, params, and metrics comply with the unified MLflow schema."""
    missing_tags = [k for k in REQUIRED_TAGS if not tags.get(k)]
    missing_params = [k for k in REQUIRED_PARAMS if k not in params]
    required_metrics = REQUIRED_TEST_METRICS if require_perceptual else ("test_psnr", "test_ssim")
    missing_metrics = [k for k in required_metrics if k not in metrics]
    if missing_tags or missing_params or missing_metrics:
        raise ValueError(
            f"MLflow standard validation failed: "
            f"missing_tags={missing_tags}, missing_params={missing_params}, missing_metrics={missing_metrics}"
        )


def log_pytorch_model_compat(
    model,
    artifact_name: str = "model",
    registered_model_name: Optional[str] = None,
    input_example=None,
):
    """Log a PyTorch model cleanly across MLflow 2.x and 3.x without slow export/env probing."""
    import mlflow.pytorch
    from mlflow.models import infer_signature
    import torch

    sig_params = inspect.signature(mlflow.pytorch.log_model).parameters
    kwargs: Dict[str, Any] = {
        "pytorch_model": model,
        "await_registration_for": 300,
        "pip_requirements": ["torch", "torchvision"],
    }
    if "serialization_format" in sig_params:
        kwargs["serialization_format"] = "pickle"
    if "name" in sig_params and mlflow.__version__.startswith("3"):
        kwargs["name"] = artifact_name
    else:
        kwargs["artifact_path"] = artifact_name
    if registered_model_name is not None:
        kwargs["registered_model_name"] = registered_model_name
    if input_example is not None:
        with torch.no_grad():
            sample_out = model(torch.from_numpy(input_example)).cpu().numpy()
        kwargs["signature"] = infer_signature(input_example, sample_out)
    return mlflow.pytorch.log_model(**kwargs)
