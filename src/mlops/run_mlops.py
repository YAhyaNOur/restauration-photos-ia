"""Run the complete Person 2 MLOps pipeline (Registry, Monitoring, API Resolver) without re-training."""

import argparse
import json
from pathlib import Path
from typing import Optional

from src.mlops.monitoring import run_monitoring_suite
from src.mlops.paths import ROOT_DIR
from src.mlops.production_model import DEFAULT_MODEL_NAME, get_production_model_info, load_production_model
from src.mlops.registry import setup_and_promote_registry


def run_all(
    tracking_uri: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    fresh: bool = False,
    sla_ms: float = 250.0,
    root: Optional[Path] = None,
) -> dict:
    """Execute registry setup/promotion, monitoring suite, and API resolver verification."""
    base = root or ROOT_DIR
    if fresh and tracking_uri is None:
        db_file = base / "mlflow.db"
        if db_file.exists():
            raise FileExistsError(
                f"Refusing to delete existing MLflow database at {db_file}. "
                "Existing experiments and artifacts are protected."
            )

    registry_report = setup_and_promote_registry(
        tracking_uri=tracking_uri,
        model_name=model_name,
        root=base,
    )
    monitoring_report = run_monitoring_suite(
        tracking_uri=tracking_uri,
        model_name=model_name,
        sla_ms=sla_ms,
        root=base,
    )
    prod_info = get_production_model_info(
        model_name=model_name,
        tracking_uri=tracking_uri,
        root=base,
    )
    model, device, _ = load_production_model(
        model_name=model_name,
        tracking_uri=tracking_uri,
        root=base,
    )
    _ = model, device

    return {
        "registry": registry_report,
        "monitoring": monitoring_report,
        "api_production_model": prod_info,
    }


def main():
    parser = argparse.ArgumentParser(description="Execute Person 2 MLOps pipeline on existing checkpoints")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--fresh", action="store_true", help="Reset local mlflow.db before populating")
    parser.add_argument("--sla-ms", type=float, default=250.0)
    args = parser.parse_args()

    result = run_all(
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
        fresh=args.fresh,
        sla_ms=args.sla_ms,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
