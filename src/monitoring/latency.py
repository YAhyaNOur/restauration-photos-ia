"""Inference latency and throughput monitoring for SRGAN super-resolution."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class InferenceRecord:
    """Single inference latency measurement record."""

    timestamp_utc: str
    model_name: str
    model_version: str
    model_stage: str
    device: str
    input_width: int
    input_height: int
    output_width: int
    output_height: int
    latency_ms: float
    throughput_mpix_per_s: float
    sla_threshold_ms: float
    sla_breach: bool
    image_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize record to dictionary."""
        return asdict(self)


def summarize_latency(records: Iterable[InferenceRecord]) -> Dict[str, Any]:
    """Compute aggregate latency statistics (count, mean, p50, p95, min, max, SLA breaches)."""
    items = list(records)
    if not items:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "mean_throughput_mpix_per_s": 0.0,
            "sla_breach_count": 0,
            "sla_breach_rate": 0.0,
        }

    latencies = sorted(r.latency_ms for r in items)
    throughputs = [r.throughput_mpix_per_s for r in items]
    breaches = sum(1 for r in items if r.sla_breach)
    n = len(latencies)
    p50_idx = min(n - 1, int(round(0.50 * (n - 1))))
    p95_idx = min(n - 1, int(round(0.95 * (n - 1))))

    return {
        "count": n,
        "mean_ms": sum(latencies) / n,
        "p50_ms": latencies[p50_idx],
        "p95_ms": latencies[p95_idx],
        "min_ms": latencies[0],
        "max_ms": latencies[-1],
        "mean_throughput_mpix_per_s": sum(throughputs) / n,
        "sla_breach_count": breaches,
        "sla_breach_rate": breaches / n,
    }


class InferenceMonitor:
    """Tracks per-request inference latency and writes structured JSONL logs."""

    def __init__(
        self,
        log_path: str | Path = "logs/inference_latency.jsonl",
        sla_threshold_ms: float = 2000.0,
        model_name: str = "SRGAN_x4",
        model_version: str = "run2_epoch18",
        model_stage: str = "Production",
        scale: int = 4,
    ) -> None:
        self.log_path = Path(log_path)
        self.sla_threshold_ms = float(sla_threshold_ms)
        self.model_name = model_name
        self.model_version = str(model_version)
        self.model_stage = model_stage
        self.scale = int(scale)
        self.records: List[InferenceRecord] = []

    def record(
        self,
        latency_ms: float,
        input_size: Tuple[int, int],
        output_size: Optional[Tuple[int, int]] = None,
        device: str = "cpu",
        image_id: Optional[str] = None,
        persist: bool = True,
    ) -> InferenceRecord:
        """Record a measured inference call and optionally append it to JSONL log."""
        in_w, in_h = int(input_size[0]), int(input_size[1])
        if output_size is None:
            out_w, out_h = in_w * self.scale, in_h * self.scale
        else:
            out_w, out_h = int(output_size[0]), int(output_size[1])

        elapsed_s = max(float(latency_ms) / 1000.0, 1e-9)
        megapixels = (out_w * out_h) / 1_000_000.0
        rec = InferenceRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model_name=self.model_name,
            model_version=self.model_version,
            model_stage=self.model_stage,
            device=str(device),
            input_width=in_w,
            input_height=in_h,
            output_width=out_w,
            output_height=out_h,
            latency_ms=float(latency_ms),
            throughput_mpix_per_s=megapixels / elapsed_s,
            sla_threshold_ms=self.sla_threshold_ms,
            sla_breach=float(latency_ms) > self.sla_threshold_ms,
            image_id=image_id,
        )
        self.records.append(rec)
        if persist:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict()) + "\n")
        return rec

    @contextmanager
    def track(
        self,
        input_size: Tuple[int, int],
        output_size: Optional[Tuple[int, int]] = None,
        device: str = "cpu",
        image_id: Optional[str] = None,
        persist: bool = True,
    ):
        """Context manager that measures elapsed wall-clock latency for one inference call."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.record(
                latency_ms=elapsed_ms,
                input_size=input_size,
                output_size=output_size,
                device=device,
                image_id=image_id,
                persist=persist,
            )

    def summary(self) -> Dict[str, Any]:
        """Return aggregate latency statistics for all recorded calls in this session."""
        return summarize_latency(self.records)

    @classmethod
    def load_jsonl(cls, log_path: str | Path) -> List[InferenceRecord]:
        """Load previously persisted JSONL latency records."""
        path = Path(log_path)
        if not path.exists():
            return []
        loaded: List[InferenceRecord] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                loaded.append(InferenceRecord(**json.loads(line)))
        return loaded
