"""Tests for standardized MLflow logging and Staging/Production registry transitions."""

import json
from pathlib import Path
import shutil
import tempfile

from src.models.mlflow_registry import (
    build_standard_params,
    build_standard_tags,
    log_standardized_run,
    register_and_transition_model,
    resolve_registry_model,
)


def test_standardized_logging_and_registry_promotion():
    """Verify standardized schema logging and Staging -> Production model promotion."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlflow_test_"))
    try:
        uri = f"sqlite:///{(tmp_dir / 'mlflow.db').as_posix()}"
        dummy_ckpt = tmp_dir / "srgan_generator_best.pt"
        dummy_ckpt.write_bytes(b"checkpoint-bytes-for-test")

        cfg = {
            "degrade": {"scale": 4},
            "model": {"num_blocks": 16, "num_features": 64},
            "train": {"seed": 42},
            "data": {"patch_size_lr": 64, "patch_size_hr": 256},
        }
        tags = build_standard_tags(model_type="srgan", person="Person 2", session_name="test_session")
        params = build_standard_params("SRGAN", 1e-4, 8, 20, cfg)
        metrics = {"test_psnr": 22.9733, "test_ssim": 0.5396, "test_lpips": 0.4332, "test_fid": 194.17}

        run_id = log_standardized_run(
            experiment_name="Test_SR_Comparison",
            run_name="test_srgan_run",
            tags=tags,
            params=params,
            metrics=metrics,
            checkpoint_path=dummy_ckpt,
            tracking_uri=uri,
        )
        reg_staging = register_and_transition_model(
            run_id=run_id,
            model_name="Test_SR_Generator",
            stage="Staging",
            version_tags={"checkpoint_path": str(dummy_ckpt)},
            tracking_uri=uri,
        )
        assert reg_staging["stage"] == "Staging"

        reg_prod = register_and_transition_model(
            run_id=run_id,
            model_name="Test_SR_Generator",
            stage="Production",
            version_tags={"checkpoint_path": str(dummy_ckpt)},
            tracking_uri=uri,
        )
        assert reg_prod["stage"] == "Production"

        resolved = resolve_registry_model(
            model_name="Test_SR_Generator",
            stage_or_alias="Production",
            tracking_uri=uri,
        )
        assert resolved is not None
        assert resolved["version"] == reg_prod["version"]
        assert json.loads(json.dumps(resolved))["alias"] == "production"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
