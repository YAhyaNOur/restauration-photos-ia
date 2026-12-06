"""Tests for inference latency monitoring and input data drift detection."""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from src.monitoring.data_drift import DriftMonitor, build_reference_profile, check_batch_drift, check_drift
from src.monitoring.latency import InferenceMonitor, summarize_latency


def test_inference_monitor_tracks_latency_and_sla(tmp_path: Path):
    """Verify InferenceMonitor records latency, throughput, SLA breaches, and JSONL persistence."""
    log_file = tmp_path / "latency.jsonl"
    monitor = InferenceMonitor(log_path=log_file, sla_threshold_ms=100.0, scale=4)

    monitor.record(latency_ms=50.0, input_size=(64, 64), device="cpu", image_id="img1")
    monitor.record(latency_ms=150.0, input_size=(64, 64), device="cpu", image_id="img2")

    with monitor.track(input_size=(64, 64), device="cpu", image_id="img3"):
        pass

    summary = monitor.summary()
    assert summary["count"] == 3
    assert summary["sla_breach_count"] == 1
    assert summary["min_ms"] <= summary["p50_ms"] <= summary["p95_ms"] <= summary["max_ms"]

    loaded = InferenceMonitor.load_jsonl(log_file)
    assert len(loaded) == 3
    assert summarize_latency(loaded)["count"] == 3


def test_data_drift_detects_shifted_image(tmp_path: Path):
    """Verify DriftMonitor accepts in-distribution samples and flags shifted inputs."""
    rng = np.random.default_rng(42)
    ref_paths = []
    for i in range(4):
        arr = rng.integers(90, 160, size=(64, 64, 3), dtype=np.uint8)
        p = tmp_path / f"ref_{i}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        ref_paths.append(p)

    profile_path = tmp_path / "ref_profile.json"
    profile = build_reference_profile(ref_paths, output_path=profile_path)
    assert profile["n_reference_images"] == 4

    ok_img = Image.fromarray(rng.integers(90, 160, size=(64, 64, 3), dtype=np.uint8), mode="RGB")
    ok_res = check_drift(ok_img, profile, sample_id="in_dist")
    assert ok_res["drift_detected"] is False

    bright_img = Image.fromarray(np.full((64, 64, 3), 250, dtype=np.uint8), mode="RGB")
    monitor = DriftMonitor(reference_profile_path=profile_path, log_path=tmp_path / "drift.jsonl")
    drift_res = monitor.evaluate_image(bright_img, sample_id="bright_shift")
    assert drift_res["drift_detected"] is True
    assert drift_res["severity"] == "DRIFT"
    assert (tmp_path / "drift.jsonl").exists()

    batch_ok = check_batch_drift(ref_paths, profile, batch_id="ref_batch")
    assert batch_ok["drift_detected"] is False
    assert batch_ok["batch_size"] == 4
