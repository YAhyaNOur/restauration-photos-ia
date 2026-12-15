"""Tests for read-only CT request checks using temporary fixtures only."""

from pathlib import Path

import pytest
import yaml

from scripts.validate_ct_request import validate_ct_request


def _valid_ct_workspace(root: Path) -> Path:
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw.dvc").write_text("outs: []\n", encoding="utf-8")
    for dataset in ("DIV2K_train_HR", "DIV2K_valid_HR"):
        path = root / "data" / "raw" / dataset
        path.mkdir()
        (path / "fixture.png").write_bytes(b"fixture-only")
    for checkpoint in ("srresnet_best.pt", "srgan_generator_best.pt"):
        path = root / "checkpoints" / checkpoint
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fixture-only")
    config = {
        "degrade": {"scale": 4},
        "model": {"scale": 4},
        "data": {"raw_train_hr": "data/raw/DIV2K_train_HR", "raw_valid_hr": "data/raw/DIV2K_valid_HR"},
        "srgan": {"generator_lr": 1e-4, "discriminator_lr": 5e-5, "epochs": 1, "select_metric": "val_lpips"},
    }
    config_path = root / "configs" / "srgan_config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_ct_request_validation_is_read_only_and_requires_isolated_outputs(tmp_path: Path):
    _valid_ct_workspace(tmp_path)

    report = validate_ct_request(
        root=tmp_path,
        config_path="configs/srgan_config.yaml",
        candidate_output="artifacts/ct-candidates/request-1",
        trigger_source="reviewed-input-drift",
    )

    assert report["status"] == "validated_for_review"
    assert report["training_executed"] is False
    assert report["dvc_fetch_or_reproduction_executed"] is False
    assert report["mlflow_modified"] is False
    assert report["trigger_source"] == "reviewed-input-drift"
    assert Path(report["candidate_output"]).is_relative_to(tmp_path.resolve())


def test_ct_request_reports_missing_dataset_and_rejects_protected_checkpoint_output(tmp_path: Path):
    _valid_ct_workspace(tmp_path)
    missing_data_dir = tmp_path / "data" / "raw" / "DIV2K_valid_HR"
    (missing_data_dir / "fixture.png").unlink()
    missing_data_dir.rmdir()
    report = validate_ct_request(tmp_path, "configs/srgan_config.yaml", "artifacts/ct-candidates/1")
    assert report["status"] == "validated_for_review"
    assert report["dataset_status"] == "unavailable"
    assert report["training_prerequisites_met"] is False
    assert any(path.endswith("DIV2K_valid_HR") for path in report["missing_dataset_directories"])

    valid_data_dir = tmp_path / "data" / "raw" / "DIV2K_valid_HR"
    valid_data_dir.mkdir()
    (valid_data_dir / "fixture.png").write_bytes(b"fixture-only")
    with pytest.raises(ValueError, match="outside the protected checkpoints directory"):
        validate_ct_request(tmp_path, "configs/srgan_config.yaml", "checkpoints/candidate.pt")


def test_ct_request_reports_missing_ignored_checkpoints_without_fetching_or_training(tmp_path: Path):
    _valid_ct_workspace(tmp_path)
    (tmp_path / "checkpoints" / "srgan_generator_best.pt").unlink()

    report = validate_ct_request(tmp_path, "configs/srgan_config.yaml", "artifacts/ct-candidates/request-2")

    assert report["dataset_status"] == "available"
    assert report["training_prerequisites_met"] is False
    assert report["missing_checkpoints"] == ["checkpoints/srgan_generator_best.pt"]
    assert report["dvc_fetch_or_reproduction_executed"] is False
    assert report["training_executed"] is False


def test_ct_request_refuses_existing_output(tmp_path: Path):
    _valid_ct_workspace(tmp_path)
    output = tmp_path / "artifacts" / "ct-candidates" / "request-1"
    output.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        validate_ct_request(tmp_path, "configs/srgan_config.yaml", output)
