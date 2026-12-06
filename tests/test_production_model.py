"""Tests for Production model path resolution and API provider integration."""

import json
from pathlib import Path

from backend.app.model_provider import get_model_provider
from src.models.production_model import get_production_model_info, get_production_model_path


def test_production_model_resolver_and_api_provider():
    """Verify Production checkpoint path resolves cleanly with SHA-256 verification."""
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
