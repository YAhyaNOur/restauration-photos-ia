"""Tests for safe Prefect orchestration helpers without launching DVC or training."""

import json
from pathlib import Path

import pytest
import yaml

from src.orchestration import prefect_flow


def _make_valid_project(root: Path) -> Path:
    (root / "src" / "models").mkdir(parents=True)
    (root / "src" / "models" / "evaluate_srgan.py").write_text("# evaluator fixture\n", encoding="utf-8")
    (root / "dvc.yaml").write_text(
        yaml.safe_dump(
            {
                "stages": {
                    "evaluate_srgan": {
                        "cmd": "python src/models/evaluate_srgan.py --split test",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    for relative in prefect_flow.REQUIRED_PATHS:
        path = root / relative
        if relative.name == "params.yaml" or relative.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n", encoding="utf-8")
        else:
            path.mkdir(parents=True, exist_ok=True)
    return root


def test_validation_reports_missing_data_without_running_pipeline(tmp_path: Path):
    root = _make_valid_project(tmp_path)
    (root / "data" / "raw" / "DIV2K_train_HR").rmdir()

    report = prefect_flow.validate_project(root)

    assert report["status"] == "blocked"
    assert "data/raw/DIV2K_train_HR" in report["missing_resources"]
    assert report["training_enabled"] is False
    assert report["dvc_reproduction_executed"] is False


def test_new_data_request_flow_is_validation_only(tmp_path: Path):
    root = _make_valid_project(tmp_path)
    (root / "data" / "raw.dvc").write_text("outs: []\n", encoding="utf-8")

    report = prefect_flow.srgan_new_data_request_flow(str(root))

    assert report["request_status"] == "ready_for_review"
    assert report["dvc_fetch_executed"] is False
    assert report["dvc_reproduction_executed"] is False
    assert report["training_executed"] is False


def test_prefect_deployment_defines_paused_safe_schedule():
    deployment_file = prefect_flow.PROJECT_ROOT / "prefect.yaml"
    config = yaml.safe_load(deployment_file.read_text(encoding="utf-8"))
    validation = next(item for item in config["deployments"] if item["name"] == "weekly-safe-validation")
    request = next(item for item in config["deployments"] if item["name"] == "new-data-request-review")

    assert validation["parameters"] == {"mode": "validate"}
    assert validation["schedules"][0]["active"] is False
    assert validation["work_pool"]["name"] == "srgan-local-process"
    assert request["entrypoint"].endswith(":srgan_new_data_request_flow")


def test_compose_orchestration_starts_server_deployment_and_worker_safely():
    compose = yaml.safe_load((prefect_flow.PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    server = services["prefect-server"]
    deploy = services["prefect-deploy"]
    worker = services["prefect-worker"]

    assert "orchestration" in server["profiles"]
    assert "orchestration" in deploy["profiles"]
    assert "orchestration" in worker["profiles"]
    assert deploy["depends_on"]["prefect-server"]["condition"] == "service_healthy"
    assert worker["depends_on"]["prefect-deploy"]["condition"] == "service_completed_successfully"
    assert worker["environment"]["PREFECT_API_URL"] == "http://prefect-server:4200/api"
    assert worker["command"][-1] == "process"
    assert "prefect deploy --all" in deploy["command"]
    assert "./:/workspace:ro" in deploy["volumes"]
    assert "./:/workspace:ro" in worker["volumes"]


def test_dvc_definition_declares_existing_pipeline_without_running_it():
    root = prefect_flow.PROJECT_ROOT
    dvc_config = yaml.safe_load((root / "dvc.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    stages = dvc_config["stages"]

    assert set(stages) == {
        "split",
        "degrade_train",
        "degrade_valid",
        "train",
        "evaluate",
        "train_srgan",
        "evaluate_srgan",
    }
    assert {"degrade", "model", "data", "train", "srgan"} <= set(params)
    assert "checkpoints/srgan_generator_best.pt" in stages["train_srgan"]["outs"]
    assert "metrics/srgan_test_metrics.json" in str(stages["evaluate_srgan"]["metrics"])
    assert (root / "data" / "raw.dvc").is_file()
    dvc_remote_config = (root / ".dvc" / "config").read_text(encoding="utf-8")
    assert "remote = storage" in dvc_remote_config
    assert 'remote "storage"' in dvc_remote_config
    assert "gdrive://" in dvc_remote_config


def test_evaluation_reuses_existing_script_and_isolates_outputs(tmp_path: Path, monkeypatch):
    root = _make_valid_project(tmp_path)
    comparison = root / "metrics" / "comparison_report.json"
    comparison.parent.mkdir(parents=True, exist_ok=True)
    comparison.write_text("preserve this report", encoding="utf-8")
    executed = {}

    def fake_subprocess_run(command, cwd, check):
        executed["command"] = command
        executed["cwd"] = Path(cwd)
        executed["check"] = check
        for option, contents in (
            ("--metrics-out", {"psnr": 23.0}),
            ("--baseline-out", {"model": "SRResNet"}),
            ("--comparison-out", {"comparison": "fixture"}),
        ):
            output_path = Path(command[command.index(option) + 1])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(contents), encoding="utf-8")

    monkeypatch.setattr(prefect_flow.subprocess, "run", fake_subprocess_run)
    result = prefect_flow.evaluate_existing_srgan(str(root))

    command = executed["command"]
    assert "src/models/evaluate_srgan.py" in Path(command[1]).as_posix()
    assert "train_srgan.py" not in " ".join(command)
    assert executed["cwd"] == root.resolve()
    assert executed["check"] is True
    assert all(
        Path(command[command.index(option) + 1]).parent != root / "metrics"
        for option in ("--metrics-out", "--baseline-out", "--comparison-out")
    )
    assert result == {"psnr": 23.0}
    assert comparison.read_text(encoding="utf-8") == "preserve this report"


def test_training_mode_is_rejected_before_any_command(tmp_path: Path, monkeypatch):
    _make_valid_project(tmp_path)

    def fail_if_called(*_args, **_kwargs):
        pytest.fail("No subprocess may start in training mode")

    monkeypatch.setattr(prefect_flow.subprocess, "run", fail_if_called)
    with pytest.raises(PermissionError, match="explicit training_opt_in"):
        prefect_flow.srgan_workflow(mode="train", root=str(tmp_path))

    with pytest.raises(PermissionError, match="human approval reference"):
        prefect_flow.srgan_workflow(mode="train", root=str(tmp_path), training_opt_in=True)

    with pytest.raises(PermissionError, match="cannot isolate candidate output"):
        prefect_flow.srgan_workflow(
            mode="train",
            root=str(tmp_path),
            training_opt_in=True,
            approval_reference="manual-review-1",
        )


def test_evaluation_is_blocked_when_data_is_missing(tmp_path: Path, monkeypatch):
    _make_valid_project(tmp_path)
    (tmp_path / "data" / "raw" / "DIV2K_train_HR").rmdir()

    def fail_if_called(*_args, **_kwargs):
        pytest.fail("Evaluation must not start when required data is missing")

    monkeypatch.setattr(prefect_flow.subprocess, "run", fail_if_called)
    with pytest.raises(RuntimeError, match="Evaluation prerequisites are missing"):
        prefect_flow.evaluate_existing_srgan(str(tmp_path))
