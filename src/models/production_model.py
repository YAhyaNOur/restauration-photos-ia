"""Production model path resolver for API and inference consumers (Person 2 -> Person 3)."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.models.mlflow_registry import REGISTERED_MODEL_NAME, compute_sha256, resolve_registry_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "configs" / "production_model.json"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "srgan_generator_best.pt"


def _ensure_person1_on_path() -> None:
    """Allow importing Person 1's SRResNet architecture from third_party_person1 without duplicating it."""
    person1_root = PROJECT_ROOT / "third_party_person1"
    import sys

    if (PROJECT_ROOT / "src" / "models" / "srresnet.py").exists():
        return
    if person1_root.exists() and str(person1_root) not in sys.path:
        sys.path.append(str(person1_root))


def get_production_model_info(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    tracking_uri: Optional[str] = None,
    registered_model_name: str = REGISTERED_MODEL_NAME,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    """Resolve the Production SRGAN model path and metadata.

    Resolution order:
      1. `SRGAN_PRODUCTION_CHECKPOINT` environment variable (if set).
      2. MLflow Model Registry (`Production` stage / `production` alias) checkpoint tag.
      3. Canonical `configs/production_model.json` manifest (or `checkpoints/srgan_generator_best.pt`).
    """
    manifest: Dict[str, Any] = {}
    mpath = Path(manifest_path)
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    resolved_source = "manifest_fallback"
    registry_info: Optional[Dict[str, Any]] = None
    ckpt_candidate = Path(manifest.get("checkpoint_path", DEFAULT_CHECKPOINT_PATH))
    if not ckpt_candidate.is_absolute():
        ckpt_candidate = PROJECT_ROOT / ckpt_candidate

    env_override = os.environ.get("SRGAN_PRODUCTION_CHECKPOINT")
    if env_override:
        ckpt_candidate = Path(env_override)
        resolved_source = "env_override"
    else:
        try:
            registry_info = resolve_registry_model(
                model_name=registered_model_name,
                stage_or_alias="Production",
                tracking_uri=tracking_uri,
            )
        except Exception:
            registry_info = None

        if registry_info is not None:
            tag_ckpt = registry_info.get("tags", {}).get("checkpoint_path")
            if tag_ckpt:
                tag_path = Path(tag_ckpt)
                if not tag_path.is_absolute():
                    tag_path = PROJECT_ROOT / tag_path
                if tag_path.exists():
                    ckpt_candidate = tag_path
                    resolved_source = "mlflow_registry"

    if not ckpt_candidate.exists():
        raise FileNotFoundError(f"Production model checkpoint not found: {ckpt_candidate}")

    actual_sha256 = compute_sha256(ckpt_candidate)
    expected_sha256 = manifest.get("checkpoint_sha256")
    checksum_ok = (expected_sha256 is None) or (actual_sha256 == expected_sha256)
    if verify_checksum and not checksum_ok:
        raise ValueError(
            f"Checksum mismatch for Production checkpoint {ckpt_candidate}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    return {
        "model_name": manifest.get("model_name", "SRGAN"),
        "registered_model_name": registered_model_name,
        "stage": "Production",
        "resolved_via": resolved_source,
        "checkpoint_path": str(ckpt_candidate.resolve()),
        "relative_checkpoint_path": manifest.get("checkpoint_path", "checkpoints/srgan_generator_best.pt"),
        "config_path": str((PROJECT_ROOT / manifest.get("config_path", "configs/srgan_config.yaml")).resolve()),
        "checkpoint_sha256": actual_sha256,
        "checksum_verified": checksum_ok,
        "epoch": manifest.get("epoch", 18),
        "selection_metric": manifest.get("selection_metric", "val_lpips"),
        "metrics": manifest.get("metrics", {}),
        "mlflow_version": registry_info["version"] if registry_info else manifest.get("mlflow_version"),
        "mlflow_run_id": registry_info["run_id"] if registry_info else manifest.get("mlflow_run_id"),
    }


def get_production_model_path(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    tracking_uri: Optional[str] = None,
) -> Path:
    """Return the verified filesystem Path to the Production SRGAN generator checkpoint."""
    info = get_production_model_info(manifest_path=manifest_path, tracking_uri=tracking_uri)
    return Path(info["checkpoint_path"])


def load_production_generator(
    device: str = "cpu",
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    tracking_uri: Optional[str] = None,
):
    """Instantiate SRResNet generator and load the Production SRGAN weights in eval mode."""
    _ensure_person1_on_path()
    from src.models.srresnet import create_model_from_config

    info = get_production_model_info(manifest_path=manifest_path, tracking_uri=tracking_uri)
    model = create_model_from_config(info["config_path"]).to(device)
    checkpoint = torch.load(info["checkpoint_path"], map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("generator_state_dict", checkpoint))
    model.load_state_dict(state_dict)
    model.eval()
    return model, info
