"""Read-only validation for a proposed SRGAN continuous-training request."""

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def validate_ct_request(
    root: str | Path,
    config_path: str | Path,
    candidate_output: str | Path,
    trigger_source: str = "manual-review",
) -> Dict[str, Any]:
    """Validate request metadata and report whether local data/checkpoints exist.

    This function does not fetch/reproduce DVC data, write files, train, evaluate,
    or mutate MLflow. A GitHub Actions checkout normally lacks DVC-managed data
    and ignored checkpoints, so those are reported as runtime prerequisites rather
    than treated as invalid request metadata.
    """
    base = Path(root).resolve()
    if trigger_source not in {"dvc-data-update", "reviewed-input-drift", "manual-review"}:
        raise ValueError(f"Unsupported CT request source: {trigger_source}")
    config = Path(config_path)
    if not config.is_absolute():
        config = base / config
    if not config.is_file():
        raise FileNotFoundError(f"Training configuration does not exist: {config}")

    dvc_pointer = base / "data" / "raw.dvc"
    if not dvc_pointer.is_file():
        raise FileNotFoundError(f"Expected DVC data pointer is missing: {dvc_pointer}")

    settings = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    scale = settings.get("degrade", {}).get("scale")
    model_scale = settings.get("model", {}).get("scale")
    if scale != 4 or model_scale != 4:
        raise ValueError("The approved SRGAN pipeline requires both data and model scale to be 4x")
    for section, keys in {
        "data": ("raw_train_hr", "raw_valid_hr"),
        "srgan": ("generator_lr", "discriminator_lr", "epochs", "select_metric"),
    }.items():
        values = settings.get(section, {})
        missing = [key for key in keys if key not in values]
        if missing:
            raise ValueError(f"Configuration section {section!r} is missing: {', '.join(missing)}")

    dataset_dirs = [Path(settings["data"][key]) for key in ("raw_train_hr", "raw_valid_hr")]
    missing_data = [str(base / path) for path in dataset_dirs if not (base / path).is_dir()]
    image_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    empty_data = [
        str(base / path)
        for path in dataset_dirs
        if (base / path).is_dir()
        and not any(image.is_file() and image.suffix.lower() in image_suffixes for image in (base / path).iterdir())
    ]

    required_checkpoints = ("checkpoints/srresnet_best.pt", "checkpoints/srgan_generator_best.pt")
    missing_checkpoints = [checkpoint for checkpoint in required_checkpoints if not (base / checkpoint).is_file()]

    output = Path(candidate_output)
    if not output.is_absolute():
        output = base / output
    output = output.resolve()
    checkpoint_dir = (base / "checkpoints").resolve()
    try:
        output.relative_to(checkpoint_dir)
    except ValueError:
        pass
    else:
        raise ValueError("Candidate output must remain outside the protected checkpoints directory")
    try:
        output.relative_to(base)
    except ValueError as exc:
        raise ValueError("Candidate output must be inside the repository workspace") from exc
    if output.exists():
        raise FileExistsError(f"Candidate output already exists; refusing to overwrite: {output}")

    return {
        "status": "validated_for_review",
        "dataset_status": "available" if not missing_data and not empty_data else "unavailable",
        "missing_dataset_directories": missing_data,
        "empty_dataset_directories": empty_data,
        "missing_checkpoints": missing_checkpoints,
        "training_prerequisites_met": not missing_data and not empty_data and not missing_checkpoints,
        "training_executed": False,
        "dvc_fetch_or_reproduction_executed": False,
        "mlflow_modified": False,
        "candidate_output": str(output),
        "configuration": str(config),
        "trigger_source": trigger_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an SRGAN training request without running training")
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/srgan_config.yaml")
    parser.add_argument("--candidate-output", required=True)
    parser.add_argument(
        "--trigger-source",
        choices=("dvc-data-update", "reviewed-input-drift", "manual-review"),
        default="manual-review",
    )
    args = parser.parse_args()
    report = validate_ct_request(args.root, args.config, args.candidate_output, args.trigger_source)
    print(yaml.safe_dump(report, sort_keys=False))


if __name__ == "__main__":
    main()
