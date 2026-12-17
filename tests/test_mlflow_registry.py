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
    evaluate_promotion_gate,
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


@pytest.fixture
def promotion_metrics():
    production = {
        "test_psnr": 23.62,
        "test_ssim": 0.59,
        "test_lpips": 0.58,
        "test_fid": 220.5,
    }
    candidate = {
        "test_psnr": 22.97,
        "test_ssim": 0.54,
        "test_lpips": 0.43,
        "test_fid": 194.2,
    }
    return production, candidate


def test_promotion_gate_accepts_valid_candidate(promotion_metrics):
    production, candidate = promotion_metrics

    approved, reasons, deltas = evaluate_promotion_gate(candidate, production)

    assert approved is True
    assert all("PASS" in reason for reason in reasons[:4])
    assert deltas["lpips_delta"] < 0
    assert deltas["fid_delta"] < 0


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("test_lpips", 0.65),
        ("test_fid", 230.0),
        ("test_psnr", 22.61),
        ("test_ssim", 0.529),
    ],
)
def test_promotion_gate_rejects_candidate_when_one_rule_fails(promotion_metrics, metric, value):
    production, candidate = promotion_metrics
    candidate[metric] = value

    approved, reasons, _ = evaluate_promotion_gate(candidate, production)

    assert approved is False
    assert any("FAIL" in reason for reason in reasons[:4])


@pytest.mark.parametrize(
    "invalid_value",
    [None, float("nan"), float("inf"), float("-inf")],
)
@pytest.mark.parametrize("target", ["candidate", "production"])
def test_promotion_gate_rejects_missing_or_non_finite_metrics(promotion_metrics, invalid_value, target):
    production, candidate = promotion_metrics
    metrics = candidate if target == "candidate" else production
    metrics["test_fid"] = invalid_value

    approved, reasons, deltas = evaluate_promotion_gate(candidate, production)

    assert approved is False
    assert any("missing or non-finite" in reason for reason in reasons)
    assert deltas == {}


def test_promotion_gate_rejects_missing_metric(promotion_metrics):
    production, candidate = promotion_metrics
    del candidate["test_ssim"]

    approved, reasons, _ = evaluate_promotion_gate(candidate, production)

    assert approved is False
    assert any("test_ssim" in reason for reason in reasons)


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("test_lpips", 0.58),
        ("test_fid", 220.5),
    ],
)
def test_promotion_gate_requires_strict_perceptual_improvement(promotion_metrics, metric, value):
    production, candidate = promotion_metrics
    candidate[metric] = value

    approved, reasons, _ = evaluate_promotion_gate(candidate, production)

    assert approved is False
    assert any("FAIL" in reason for reason in reasons[:4])


@pytest.mark.parametrize(
    ("psnr_threshold", "ssim_threshold"),
    [
        (-1.0, 0.06),
        (1.0, -0.06),
        (float("nan"), 0.06),
        (1.0, float("inf")),
        ("invalid", 0.06),
    ],
)
def test_promotion_gate_rejects_invalid_thresholds(promotion_metrics, psnr_threshold, ssim_threshold):
    production, candidate = promotion_metrics

    approved, reasons, _ = evaluate_promotion_gate(
        candidate,
        production,
        max_psnr_drop=psnr_threshold,
        max_ssim_drop=ssim_threshold,
    )

    assert approved is False
    assert any("Invalid quality thresholds" in reason for reason in reasons)


def test_promotion_gate_requires_production_incumbent(promotion_metrics):
    _, candidate = promotion_metrics

    approved, reasons, deltas = evaluate_promotion_gate(candidate, None)

    assert approved is False
    assert any("No Production incumbent" in reason for reason in reasons)
    assert deltas == {}
