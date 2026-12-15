"""Tests for Production model path resolution and API provider integration."""

import json
from pathlib import Path

from backend.app.model_provider import ProductionModelProvider, get_model_provider
from src.models.mlflow_registry import compute_sha256
from src.models.production_model import DEFAULT_CHECKPOINT_PATH, get_production_model_info, get_production_model_path


def test_production_model_resolver_and_api_provider(tmp_path: Path):
    """Verify Production checkpoint path resolves cleanly with SHA-256 verification."""
    if DEFAULT_CHECKPOINT_PATH.exists():
        ckpt_path = get_production_model_path()
        assert ckpt_path.exists()
        assert ckpt_path.name == "srgan_generator_best.pt"

        info = get_production_model_info()
        assert info["stage"] == "Production"
        assert info["epoch"] == 18
        assert info["checksum_verified"] is True
        assert abs(info["metrics"]["test_psnr"] - 22.97329880242239) < 1e-6

        provider = get_model_provider()
        assert provider.get_checkpoint_path() == ckpt_path
        health = provider.health_payload()
        assert health["status"] == "ok"
        assert health["stage"] == "Production"
        assert json.loads(json.dumps(health))["checksum_verified"] is True
    else:
        # CI environment where *.pt weights are excluded via .gitignore
        tmp_ckpt = tmp_path / "srgan_generator_best.pt"
        tmp_ckpt.write_bytes(b"ci-dummy-checkpoint")
        tmp_manifest = tmp_path / "production_model.json"
        tmp_manifest.write_text(
            json.dumps(
                {
                    "model_name": "SRGAN",
                    "registered_model_name": "SR_SuperResolution_Generator",
                    "stage": "Production",
                    "epoch": 18,
                    "checkpoint_path": str(tmp_ckpt),
                    "checkpoint_sha256": compute_sha256(tmp_ckpt),
                    "config_path": "configs/srgan_config.yaml",
                    "metrics": {"test_psnr": 22.9733},
                }
            ),
            encoding="utf-8",
        )
        provider = ProductionModelProvider(manifest_path=tmp_manifest)
        assert provider.get_checkpoint_path() == tmp_ckpt
        health = provider.health_payload()
        assert health["status"] == "ok"
        assert health["checksum_verified"] is True
