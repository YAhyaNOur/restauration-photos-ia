"""Tests for standardized MLflow logging and Staging/Production registry transitions."""

import json
import os
from pathlib import Path
import shutil
import tempfile

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.models.mlflow_registry import (
    REGISTERED_MODEL_NAME,
    build_standard_params,
    build_standard_tags,
    log_standardized_run,
    register_and_transition_model,
    resolve_registry_model,
)


def test_standardized_logging_and_guarded_registry_promotion(monkeypatch):
    """Verify Staging registration and guarded Production promotion."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="mlflow_test_"))
    original_cwd = Path.cwd()
    try:
        uri = f"sqlite:///{(tmp_dir / 'mlflow.db').as_posix()}"
        monkeypatch.chdir(tmp_dir)
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        mlflow.create_experiment(
            "Test_SR_Comparison",
            artifact_location=(tmp_dir / "artifacts").as_uri(),
        )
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
        incumbent_run_id = log_standardized_run(
            experiment_name="Test_SR_Comparison",
            run_name="incumbent_run",
            tags=build_standard_tags(model_type="srresnet", person="Person 1", session_name="incumbent"),
            params=build_standard_params("SRResNet", 1e-4, 8, 20, cfg),
            metrics={"test_psnr": 23.6, "test_ssim": 0.59, "test_lpips": 0.58, "test_fid": 220.5},
            checkpoint_path=dummy_ckpt,
            tracking_uri=uri,
        )
        client = MlflowClient(tracking_uri=uri)
        client.create_registered_model(REGISTERED_MODEL_NAME)
        incumbent_version = client.create_model_version(
            name=REGISTERED_MODEL_NAME,
            source=f"runs:/{incumbent_run_id}/models",
            run_id=incumbent_run_id,
        )
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias="production",
            version=incumbent_version.version,
        )
        client.transition_model_version_stage(
            name=REGISTERED_MODEL_NAME,
            version=incumbent_version.version,
            stage="Production",
            archive_existing_versions=False,
        )

        reg_staging = register_and_transition_model(
            run_id=run_id,
            model_name=REGISTERED_MODEL_NAME,
            stage="Staging",
            version_tags={"checkpoint_path": str(dummy_ckpt)},
            tracking_uri=uri,
        )
        assert reg_staging["stage"] == "Staging"

        with pytest.raises(ValueError, match="explicit approval is required"):
            register_and_transition_model(
                run_id=run_id,
                model_name=REGISTERED_MODEL_NAME,
                stage="Production",
                tracking_uri=uri,
            )

        reg_prod = register_and_transition_model(
            run_id=run_id,
            model_name=REGISTERED_MODEL_NAME,
            stage="Production",
            version_tags={"checkpoint_path": str(dummy_ckpt)},
            tracking_uri=uri,
            approve_production=True,
        )
        assert reg_prod["stage"] == "Production"

        resolved = resolve_registry_model(
            model_name=REGISTERED_MODEL_NAME,
            stage_or_alias="Production",
            tracking_uri=uri,
        )
        assert resolved is not None
        assert resolved["version"] == reg_prod["version"]
        assert json.loads(json.dumps(resolved))["alias"] == "production"
    finally:
        os.chdir(original_cwd)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_mlflow_container_seed_script_keeps_candidates_in_staging():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "register_existing_run_to_mlflow.py").read_text(encoding="utf-8")

    assert 'stage_intent="Staging"' in script
    assert 'stage="Staging"' in script
    assert 'stage="Production"' not in script
    assert "production_model.json" not in script
