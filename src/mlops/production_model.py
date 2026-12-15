"""API-facing Production model resolver backed by MLflow Model Registry and pointer fallback."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from src.models.mlflow_registry import REGISTERED_MODEL_NAME

from src.mlops.mlflow_standard import configure_mlflow, get_tracking_uri
from src.mlops.paths import ROOT_DIR, get_default_config_path, import_srresnet

DEFAULT_MODEL_NAME = REGISTERED_MODEL_NAME
POINTER_REL_PATH = Path("configs/production_model.json")


def _resolve_checkpoint_from_run(client, run_id: str, base: Path) -> Optional[Path]:
    """Locate a .pt checkpoint from run tags or MLflow run artifacts."""
    run = client.get_run(run_id)
    tag_ckpt = run.data.tags.get("checkpoint_path")
    if tag_ckpt:
        candidate = Path(tag_ckpt)
        resolved = candidate if candidate.is_absolute() else base / candidate
        if resolved.exists():
            return resolved

    try:
        artifacts = client.list_artifacts(run_id, path="checkpoints")
        for art in artifacts:
            if art.path.endswith(".pt"):
                local_file = Path(client.download_artifacts(run_id, art.path))
                if local_file.exists():
                    return local_file
    except Exception:
        pass
    return None


def get_production_model_info(
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: Optional[str] = None,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return metadata and resolved filesystem path of the current Production model.

    Queries the MLflow Model Registry first (stage='Production', then alias='production'),
    and falls back to configs/production_model.json if the registry is unavailable.
    """
    base = root or ROOT_DIR
    uri = get_tracking_uri(tracking_uri=tracking_uri, root=base)

    # 1. Try live MLflow Model Registry
    try:
        client = configure_mlflow(tracking_uri=uri, root=base)
        versions = client.search_model_versions(f"name='{model_name}'")
        prod_mv = next((mv for mv in versions if mv.current_stage == "Production"), None)

        if prod_mv is None and hasattr(client, "get_model_version_by_alias"):
            try:
                prod_mv = client.get_model_version_by_alias(model_name, "production")
            except Exception:
                prod_mv = None

        if prod_mv is not None:
            run = client.get_run(prod_mv.run_id)
            ckpt_path: Optional[Path] = None
            mv_ckpt = prod_mv.tags.get("checkpoint_path")
            if mv_ckpt:
                c = Path(mv_ckpt)
                c = c if c.is_absolute() else base / c
                if c.exists():
                    ckpt_path = c
            if ckpt_path is None:
                ckpt_path = _resolve_checkpoint_from_run(client, prod_mv.run_id, base)

            rel_ckpt = (
                ckpt_path.relative_to(base).as_posix()
                if ckpt_path is not None and ckpt_path.is_relative_to(base)
                else (str(ckpt_path) if ckpt_path is not None else None)
            )
            return {
                "source": "mlflow_registry",
                "model_name": model_name,
                "version": str(prod_mv.version),
                "stage": prod_mv.current_stage,
                "model_family": prod_mv.tags.get("model_family", run.data.tags.get("model_family")),
                "mlflow_model_uri": f"models:/{model_name}/Production",
                "mlflow_version_uri": f"models:/{model_name}/{prod_mv.version}",
                "mlflow_run_id": prod_mv.run_id,
                "tracking_uri": uri,
                "checkpoint_path": rel_ckpt,
                "checkpoint_abspath": str(ckpt_path.resolve()) if ckpt_path is not None else None,
                "metrics": {k: run.data.metrics.get(k) for k in ("test_psnr", "test_ssim", "test_lpips", "test_fid")},
            }
    except Exception:
        pass

    # 2. Fallback to configs/production_model.json pointer
    pointer_file = base / POINTER_REL_PATH
    if pointer_file.exists():
        data = json.loads(pointer_file.read_text(encoding="utf-8"))
        raw_ckpt = data.get("checkpoint_path")
        ckpt_path = None
        if raw_ckpt:
            c = Path(raw_ckpt)
            c = c if c.is_absolute() else base / c
            if c.exists():
                ckpt_path = c
        data["source"] = "pointer_fallback"
        data["checkpoint_abspath"] = str(ckpt_path.resolve()) if ckpt_path is not None else None
        return data

    raise RuntimeError(
        f"No Production model found in MLflow Registry ('{model_name}') or {pointer_file}. "
        "Run 'python -m src.mlops.registry --action setup-and-promote' first."
    )


def get_production_model_path(
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: Optional[str] = None,
    root: Optional[Path] = None,
) -> Path:
    """Return the verified local Path to the Production model checkpoint (.pt)."""
    info = get_production_model_info(model_name=model_name, tracking_uri=tracking_uri, root=root)
    abspath = info.get("checkpoint_abspath")
    if not abspath or not Path(abspath).exists():
        raise FileNotFoundError(f"Production checkpoint file not found on disk: {info.get('checkpoint_path')}")
    return Path(abspath)


def load_production_model(
    device: Optional[torch.device] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: Optional[str] = None,
    config_path: Optional[Path] = None,
    root: Optional[Path] = None,
):
    """Load the Production SR model onto device and return (model, device, metadata)."""
    base = root or ROOT_DIR
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    info = get_production_model_info(model_name=model_name, tracking_uri=tracking_uri, root=base)
    ckpt_path = Path(info["checkpoint_abspath"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Production checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(cfg, dict):
        cfg_file = Path(config_path) if config_path else get_default_config_path(root=base)
        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))

    SRResNet, _ = import_srresnet()
    model_cfg = cfg.get("model", {})
    model = SRResNet(
        in_channels=model_cfg.get("num_channels", 3),
        out_channels=model_cfg.get("num_channels", 3),
        num_features=model_cfg.get("num_features", 64),
        num_blocks=model_cfg.get("num_blocks", 16),
        scale=model_cfg.get("scale", 4),
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint.get("generator_state_dict", checkpoint))
    model.load_state_dict(state_dict)
    model.eval()
    return model, device, info


def main():
    parser = argparse.ArgumentParser(description="Resolve the Production model path for API integration")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--path-only", action="store_true", help="Print only the local checkpoint path")
    parser.add_argument("--verify", action="store_true", help="Load model and run a 64x64->256x256 forward check")
    args = parser.parse_args()

    info = get_production_model_info(model_name=args.model_name, tracking_uri=args.tracking_uri)
    if args.verify:
        model, device, _ = load_production_model(model_name=args.model_name, tracking_uri=args.tracking_uri)
        with torch.no_grad():
            y = model(torch.zeros(1, 3, 64, 64, device=device))
        assert y.shape == (1, 3, 256, 256), f"Unexpected output shape: {y.shape}"
        info["verified_forward_shape"] = list(y.shape)

    if args.path_only:
        print(info["checkpoint_abspath"])
    else:
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
