"""Optional Prefect flow for safe SRGAN pipeline validation and evaluation.

This module never invokes training, DVC reproduction, dataset download, or the
Production registry transition. Evaluation outputs are isolated in a temporary
directory so existing project metrics are not overwritten.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

try:
    from prefect import flow, task

    PREFECT_AVAILABLE = True
except ImportError:  # Keep validation helpers importable without the optional extra.
    PREFECT_AVAILABLE = False

    def task(function=None, **_kwargs):
        if function is None:
            return lambda decorated: decorated
        return function

    def flow(function=None, **_kwargs):
        if function is None:
            return lambda decorated: decorated
        return function


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_STAGE = "evaluate_srgan"
EVALUATION_SCRIPT = Path("src/models/evaluate_srgan.py")
REQUIRED_PATHS = (
    Path("params.yaml"),
    Path("checkpoints/srgan_generator_best.pt"),
    Path("checkpoints/srresnet_best.pt"),
    Path("metrics/test_metrics.json"),
    Path("data/raw/DIV2K_train_HR"),
    Path("data/processed/train_LR"),
    Path("splits"),
)


def validate_project(root: str | Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Validate existing DVC/evaluation wiring without running any pipeline stage."""
    base = Path(root).resolve()
    dvc_file = base / "dvc.yaml"
    if not dvc_file.is_file():
        raise FileNotFoundError(f"DVC pipeline file not found: {dvc_file}")

    pipeline = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
    stages = pipeline.get("stages", {})
    stage = stages.get(EVALUATION_STAGE)
    if not isinstance(stage, dict):
        raise ValueError(f"DVC stage {EVALUATION_STAGE!r} is missing")
    command = stage.get("cmd", "")
    if "src/models/evaluate_srgan.py" not in command:
        raise ValueError("The DVC SRGAN evaluation stage does not reference the existing evaluator")
    if "train_srgan.py" in command or "dvc repro" in command:
        raise ValueError("Refusing an evaluation stage that could trigger training or DVC reproduction")
    if not (base / EVALUATION_SCRIPT).is_file():
        raise FileNotFoundError(f"Existing evaluator not found: {base / EVALUATION_SCRIPT}")

    missing = [path.as_posix() for path in REQUIRED_PATHS if not (base / path).exists()]
    return {
        "status": "ready" if not missing else "blocked",
        "root": str(base),
        "evaluation_stage": EVALUATION_STAGE,
        "evaluation_script": EVALUATION_SCRIPT.as_posix(),
        "missing_resources": missing,
        "training_enabled": False,
        "dvc_reproduction_executed": False,
    }


@task(retries=2, retry_delay_seconds=15, log_prints=True)
def validate_existing_pipeline(root: str = str(PROJECT_ROOT)) -> Dict[str, Any]:
    """Prefect task wrapper around the read-only pipeline validation."""
    return validate_project(root)


@task(log_prints=True)
def validate_new_data_request(root: str = str(PROJECT_ROOT)) -> Dict[str, Any]:
    """Validate a new DVC data snapshot request without fetching or reproducing it."""
    base = Path(root).resolve()
    pointer = base / "data" / "raw.dvc"
    if not pointer.is_file():
        raise FileNotFoundError(f"DVC raw data pointer not found: {pointer}")
    validation = validate_project(base)
    return {
        "request_status": "ready_for_review" if validation["status"] == "ready" else "blocked",
        "dvc_pointer": str(pointer),
        "pipeline_validation": validation,
        "dvc_fetch_executed": False,
        "dvc_reproduction_executed": False,
        "training_executed": False,
    }


@task(log_prints=True)
def evaluate_existing_srgan(root: str = str(PROJECT_ROOT)) -> Dict[str, Any]:
    """Run the existing SRGAN evaluator with all outputs redirected to temp storage."""
    base = Path(root).resolve()
    validation = validate_project(base)
    if validation["status"] != "ready":
        missing = ", ".join(validation["missing_resources"])
        raise RuntimeError(f"Evaluation prerequisites are missing: {missing}")

    # Protect tracked/exported results: this run returns metrics from a temporary
    # output directory and never overwrites existing project reports or examples.
    with tempfile.TemporaryDirectory(prefix="srgan-prefect-eval-") as temp_dir:
        output = Path(temp_dir)
        command = [
            sys.executable,
            str(EVALUATION_SCRIPT),
            "--config",
            "params.yaml",
            "--split",
            "test",
            "--checkpoint",
            "checkpoints/srgan_generator_best.pt",
            "--baseline-checkpoint",
            "checkpoints/srresnet_best.pt",
            "--baseline-metrics",
            "metrics/test_metrics.json",
            "--metrics-out",
            str(output / "srgan_test_metrics.json"),
            "--baseline-out",
            str(output / "srresnet_test_metrics_full.json"),
            "--comparison-out",
            str(output / "comparison_report.json"),
            "--examples-dir",
            str(output / "examples"),
        ]
        subprocess.run(command, cwd=base, check=True)
        result_path = output / "srgan_test_metrics.json"
        if not result_path.is_file():
            raise RuntimeError("The existing evaluator completed without writing its metrics output")
        return json.loads(result_path.read_text(encoding="utf-8"))


@flow(name="srgan-safe-validation-and-evaluation", log_prints=True)
def srgan_workflow(
    mode: str = "validate",
    root: str = str(PROJECT_ROOT),
    training_opt_in: bool = False,
    approval_reference: Optional[str] = None,
) -> Dict[str, Any]:
    """Default to validation; optionally evaluate using the existing Python script.

    Training is intentionally not an accepted mode because the current trainer
    hardcodes writes to the protected checkpoints directory.
    """
    if mode == "train":
        if not training_opt_in:
            raise PermissionError("Training requires the explicit training_opt_in flag.")
        if not approval_reference or not approval_reference.strip():
            raise PermissionError("Training requires a human approval reference.")
        raise PermissionError(
            "Training remains disabled: the current trainer cannot isolate candidate output from protected checkpoints."
        )
    if mode not in {"validate", "evaluate"}:
        raise ValueError("mode must be 'validate' or 'evaluate'")

    validation = validate_existing_pipeline(root)
    if mode == "validate":
        return validation
    if validation["status"] != "ready":
        return validation
    return {"validation": validation, "evaluation": evaluate_existing_srgan(root)}


@flow(name="srgan-new-data-request-validation", log_prints=True)
def srgan_new_data_request_flow(root: str = str(PROJECT_ROOT)) -> Dict[str, Any]:
    """Validate a DVC data update request without fetching data or starting CT."""
    return validate_new_data_request(root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or evaluate the existing SRGAN workflow with Prefect")
    parser.add_argument("--mode", choices=("validate", "evaluate", "train"), default="validate")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--training-opt-in", action="store_true")
    parser.add_argument("--approval-reference", default=None)
    args = parser.parse_args()

    if not PREFECT_AVAILABLE:
        raise RuntimeError("Install the optional Prefect dependency: pip install -r requirements-orchestration.txt")
    result = srgan_workflow(
        mode=args.mode,
        root=args.root,
        training_opt_in=args.training_opt_in,
        approval_reference=args.approval_reference,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
