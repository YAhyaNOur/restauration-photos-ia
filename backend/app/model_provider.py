"""Backend API provider exposing the Production SRGAN checkpoint path and monitoring hooks.

Designed for Person 3's FastAPI service (`backend/app`) so the API always loads
the verified Production model registered by Person 2.
"""

from pathlib import Path
from typing import Any, Dict, Optional

from src.models.production_model import (
    DEFAULT_MANIFEST_PATH,
    get_production_model_info,
    get_production_model_path,
    load_production_generator,
)
from src.monitoring.data_drift import DriftMonitor
from src.monitoring.latency import InferenceMonitor


class ProductionModelProvider:
    """Thread-safe lazy provider for the Production SRGAN checkpoint and MLOps monitors."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        tracking_uri: Optional[str] = None,
        drift_profile_path: str | Path = "results/metrics/reference_drift_profile.json",
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.tracking_uri = tracking_uri
        self.drift_profile_path = Path(drift_profile_path)

    def get_checkpoint_path(self) -> Path:
        """Return the resolved Production checkpoint path."""
        return get_production_model_path(manifest_path=self.manifest_path, tracking_uri=self.tracking_uri)

    def get_metadata(self) -> Dict[str, Any]:
        """Return full Production model metadata and checksum verification status."""
        return get_production_model_info(manifest_path=self.manifest_path, tracking_uri=self.tracking_uri)

    def load_model(self, device: str = "cpu"):
        """Load the Production generator in eval() mode together with its metadata."""
        return load_production_generator(
            device=device,
            manifest_path=self.manifest_path,
            tracking_uri=self.tracking_uri,
        )

    def create_monitors(self, log_dir: str | Path = "logs") -> Dict[str, Any]:
        """Instantiate inference latency and input drift monitors configured for the Production model."""
        meta = self.get_metadata()
        logs = Path(log_dir)
        return {
            "latency": InferenceMonitor(
                log_path=logs / "inference_latency.jsonl",
                model_name=meta["model_name"],
                model_version=str(meta.get("mlflow_version") or f"epoch_{meta['epoch']}"),
                model_stage=meta["stage"],
            ),
            "drift": DriftMonitor(
                reference_profile_path=self.drift_profile_path,
                log_path=logs / "data_drift.jsonl",
            ),
        }

    def health_payload(self) -> Dict[str, Any]:
        """Return an API-ready `/health` payload describing the active Production model."""
        meta = self.get_metadata()
        return {
            "status": "ok",
            "model_name": meta["model_name"],
            "registered_model": meta["registered_model_name"],
            "stage": meta["stage"],
            "epoch": meta["epoch"],
            "checkpoint_path": meta["relative_checkpoint_path"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "checksum_verified": meta["checksum_verified"],
            "resolved_via": meta["resolved_via"],
            "metrics": meta["metrics"],
        }


def get_model_provider() -> ProductionModelProvider:
    """Convenience factory returning the default ProductionModelProvider."""
    return ProductionModelProvider()
