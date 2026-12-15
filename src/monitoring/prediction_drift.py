"""Prediction-distribution monitoring without storing generated image content."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

from src.monitoring.data_drift import check_drift, compute_image_stats


class PredictionDriftMonitor:
    """Log SR output summary features and compare them to an optional SR reference."""

    def __init__(self, reference_profile_path: str | Path, log_path: str | Path) -> None:
        self.reference_profile_path = Path(reference_profile_path)
        self.log_path = Path(log_path)

    def evaluate_image(self, image: Image.Image, sample_id: Optional[str] = None) -> Dict[str, Any]:
        """Log output statistics and drift status; never persist the image itself."""
        stats = compute_image_stats(image)
        if self.reference_profile_path.is_file():
            reference = json.loads(self.reference_profile_path.read_text(encoding="utf-8"))
            result = check_drift(stats, reference, sample_id=sample_id)
            report: Dict[str, Any] = {
                **result,
                "monitoring_status": "available",
                "prediction_statistics": stats,
            }
        else:
            report = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "sample_id": sample_id,
                "monitoring_status": "reference_unavailable",
                "severity": "UNAVAILABLE",
                "drift_detected": None,
                "reference_profile": str(self.reference_profile_path),
                "prediction_statistics": stats,
                "reasons": ["A separately approved SR prediction reference profile is not configured."],
            }

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report) + "\n")
        return report

    def summary(self) -> Dict[str, Any]:
        """Return counts and the latest prediction-drift report, if any."""
        reports = []
        if self.log_path.is_file():
            with self.log_path.open("r", encoding="utf-8") as stream:
                reports = [json.loads(line) for line in stream if line.strip()]
        return {
            "reference_profile_available": self.reference_profile_path.is_file(),
            "sample_count": len(reports),
            "drift_count": sum(report.get("drift_detected") is True for report in reports),
            "unavailable_count": sum(report.get("monitoring_status") == "reference_unavailable" for report in reports),
            "latest": reports[-1] if reports else None,
        }
