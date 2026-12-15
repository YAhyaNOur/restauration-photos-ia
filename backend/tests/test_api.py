"""FastAPI endpoint tests using TestClient (CPU-safe, mocked inference)."""

import io
import json
from pathlib import Path
import shutil
import tempfile

from fastapi.testclient import TestClient
import mlflow
import numpy as np
from mlflow.tracking import MlflowClient
from PIL import Image

from backend.app.main import create_app
from backend.app.model_provider import ProductionModelProvider
from src.models.mlflow_registry import (
    REGISTERED_MODEL_NAME,
    build_standard_params,
    build_standard_tags,
    log_standardized_run,
    register_and_transition_model,
)
from src.monitoring.data_drift import build_reference_profile


def _make_png_bytes(width: int = 32, height: int = 32, fill: int = 128, random_noise: bool = False) -> bytes:
    if random_noise:
        rng = np.random.default_rng(42)
        arr = rng.integers(80, 180, size=(height, width, 3), dtype=np.uint8)
    else:
        arr = np.full((height, width, 3), fill, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_test_context(tmp_path: Path, with_checkpoint: bool = True, with_mlflow: bool = True):
    ckpt_path = tmp_path / "srgan_generator_best.pt"
    if with_checkpoint:
        ckpt_path.write_bytes(b"mock-checkpoint-bytes")

    manifest_path = tmp_path / "production_model.json"
    manifest_path.write_text(
        json.dumps(
            {
                "model_name": "SRGAN",
                "registered_model_name": REGISTERED_MODEL_NAME,
                "stage": "Production",
                "epoch": 18,
                "selection_metric": "val_lpips",
                "checkpoint_path": str(ckpt_path),
                "config_path": "configs/srgan_config.yaml",
                "metrics": {"test_psnr": 22.9733, "test_lpips": 0.4332, "test_fid": 194.17},
            }
        ),
        encoding="utf-8",
    )

    tracking_uri = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"
    if with_mlflow:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        mlflow.create_experiment(
            "Test_API_Comparison",
            artifact_location=(tmp_path / "mlartifacts").as_uri(),
        )
        cfg = {
            "degrade": {"scale": 4},
            "model": {"num_blocks": 16, "num_features": 64},
            "train": {"seed": 42},
            "data": {"patch_size_lr": 64, "patch_size_hr": 256},
        }
        run_id = log_standardized_run(
            experiment_name="Test_API_Comparison",
            run_name="test_srgan_run2",
            tags=build_standard_tags("srgan", "Person 2", "srgan_x4_run2", "Production"),
            params=build_standard_params("SRGAN", 1e-4, 8, 20, cfg),
            metrics={"test_psnr": 22.9733, "test_ssim": 0.5396, "test_lpips": 0.4332, "test_fid": 194.17},
            checkpoint_path=ckpt_path if with_checkpoint else None,
            tracking_uri=tracking_uri,
        )
        registered = register_and_transition_model(
            run_id=run_id,
            model_name=REGISTERED_MODEL_NAME,
            stage="Staging",
            version_tags={"checkpoint_path": str(ckpt_path)},
            tracking_uri=tracking_uri,
        )
        # Seed a Production entry directly as fixture state; the production helper
        # is deliberately guarded and is not the subject of these API tests.
        client = MlflowClient(tracking_uri=tracking_uri)
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias="production",
            version=registered["version"],
        )
        client.transition_model_version_stage(
            name=REGISTERED_MODEL_NAME,
            version=registered["version"],
            stage="Production",
            archive_existing_versions=False,
        )

    ref_dir = tmp_path / "ref_imgs"
    ref_dir.mkdir(exist_ok=True)
    ref_paths = []
    rng = np.random.default_rng(7)
    for idx in range(3):
        p = ref_dir / f"ref_{idx}.png"
        Image.fromarray(rng.integers(90, 170, size=(32, 32, 3), dtype=np.uint8), mode="RGB").save(p)
        ref_paths.append(p)
    profile_path = tmp_path / "ref_drift_profile.json"
    build_reference_profile(ref_paths, output_path=profile_path)

    provider = ProductionModelProvider(
        manifest_path=manifest_path,
        tracking_uri=tracking_uri,
        drift_profile_path=profile_path,
    )

    def _mock_predictor(img: Image.Image) -> Image.Image:
        return img.resize((img.width * 4, img.height * 4), Image.BICUBIC)

    app = create_app(
        provider=provider,
        predictor_fn=_mock_predictor,
        request_log_path=tmp_path / "requests.jsonl",
        latency_log_path=tmp_path / "latency.jsonl",
        drift_log_path=tmp_path / "drift.jsonl",
        drift_profile_path=profile_path,
        prediction_drift_log_path=tmp_path / "prediction_drift.jsonl",
        prediction_drift_profile_path=tmp_path / "prediction_reference.json",
        tracking_uri=tracking_uri,
    )
    return TestClient(app), app


def test_health_and_models_and_metrics_endpoints():
    tmp_dir = Path(tempfile.mkdtemp(prefix="api_test_"))
    try:
        client, _ = _build_test_context(tmp_dir)

        assert client.get("/docs").status_code == 200
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "/predict" in openapi.json()["paths"]
        assert "/monitoring/prediction-drift" in openapi.json()["paths"]

        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model_available"] is True
        assert h["model_loaded"] is True
        assert h["stage"] == "Production"
        assert h["epoch"] == 18

        r_models = client.get("/models")
        assert r_models.status_code == 200
        models = r_models.json()["registered_models"]
        assert any(m["name"] == REGISTERED_MODEL_NAME for m in models)

        r_prod = client.get("/models/production")
        assert r_prod.status_code == 200
        prod = r_prod.json()
        assert prod["stage"] == "Production"
        assert prod["local_checkpoint_available"] is True

        r_eval = client.get("/metrics/evaluation")
        assert r_eval.status_code == 200
        ev = r_eval.json()
        assert abs(ev["comparison_report"]["srgan"]["psnr"] - 22.97329880242239) < 1e-6

        r_gal = client.get("/results/gallery")
        assert r_gal.status_code == 200
        assert "visualizations" in r_gal.json()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_predict_success_and_error_cases():
    tmp_dir = Path(tempfile.mkdtemp(prefix="api_pred_"))
    try:
        client, app = _build_test_context(tmp_dir)

        # Success case
        png_bytes = _make_png_bytes(width=16, height=16, random_noise=True)
        resp = client.post("/predict", files={"file": ("sample.png", png_bytes, "image/png")})
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert resp.headers["x-input-size"] == "16x16"
        assert resp.headers["x-output-size"] == "64x64"
        assert resp.headers["x-prediction-drift-severity"] == "UNAVAILABLE"
        prediction_log = tmp_dir / "prediction_drift.jsonl"
        assert prediction_log.is_file()
        prediction_report = json.loads(prediction_log.read_text(encoding="utf-8").splitlines()[0])
        assert prediction_report["monitoring_status"] == "reference_unavailable"
        assert "prediction_statistics" in prediction_report
        with Image.open(io.BytesIO(resp.content)) as out_img:
            assert out_img.size == (64, 64)

        # Invalid image -> 400
        bad_resp = client.post("/predict", files={"file": ("bad.png", b"not-an-image", "image/png")})
        assert bad_resp.status_code == 400

        # Unsupported decodable formats and oversized dimensions are rejected before inference.
        gif_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), color="red").save(gif_buffer, format="GIF")
        unsupported = client.post("/predict", files={"file": ("sample.gif", gif_buffer.getvalue(), "image/gif")})
        assert unsupported.status_code == 415
        oversized_buffer = io.BytesIO()
        Image.new("RGB", (4097, 1), color="red").save(oversized_buffer, format="PNG")
        oversized = client.post("/predict", files={"file": ("large.png", oversized_buffer.getvalue(), "image/png")})
        assert oversized.status_code == 413

        # Inference runtime failure -> 500
        def _boom(_img: Image.Image) -> Image.Image:
            raise RuntimeError("Simulated inference error")

        app.state.predictor_fn = _boom
        err_resp = client.post("/predict", files={"file": ("sample.png", png_bytes, "image/png")})
        assert err_resp.status_code == 500

        # Missing model checkpoint -> 503
        missing_dir = tmp_dir / "missing_case"
        missing_dir.mkdir()
        missing_client, missing_app = _build_test_context(missing_dir, with_checkpoint=False, with_mlflow=False)
        # Do not let the mocked predictor stand in for model readiness in this case.
        missing_app.state.predictor_fn = None

        def _missing_model(device: str = "cpu"):
            raise FileNotFoundError("Production model checkpoint is missing.")

        missing_app.state.provider.load_model = _missing_model
        h_deg = missing_client.get("/health")
        assert h_deg.status_code == 503
        assert h_deg.json()["status"] == "degraded"
        m_resp = missing_client.post("/predict", files={"file": ("sample.png", png_bytes, "image/png")})
        assert m_resp.status_code == 503
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_monitoring_latency_and_drift_endpoints():
    tmp_dir = Path(tempfile.mkdtemp(prefix="api_mon_"))
    try:
        client, _ = _build_test_context(tmp_dir, with_mlflow=False)

        # Record latency via POST
        r1 = client.post(
            "/monitoring/latency",
            json={"latency_ms": 120.0, "input_width": 64, "input_height": 64, "device": "cpu", "image_id": "a.png"},
        )
        assert r1.status_code == 200
        assert r1.json()["recorded"]["latency_ms"] == 120.0
        assert r1.json()["summary"]["count"] == 1

        # Query summary with empty POST & GET
        r2 = client.post("/monitoring/latency")
        assert r2.status_code == 200
        assert r2.json()["summary"]["count"] == 1
        assert client.get("/monitoring/latency").status_code == 200
        prediction_drift = client.get("/monitoring/prediction-drift")
        assert prediction_drift.status_code == 200
        assert prediction_drift.json()["reference_profile_available"] is False

        request_log = tmp_dir / "requests.jsonl"
        request_events = [json.loads(line) for line in request_log.read_text(encoding="utf-8").splitlines()]
        assert request_events
        assert all("elapsed_ms" in event and "status_code" in event for event in request_events)
        assert all("query" not in event and "filename" not in event for event in request_events)

        # Drift check on in-distribution random sample vs shifted overexposed sample
        ok_png = _make_png_bytes(width=32, height=32, random_noise=True)
        d_ok = client.post("/monitoring/drift", files={"file": ("ok.png", ok_png, "image/png")})
        assert d_ok.status_code == 200
        assert d_ok.json()["drift_detected"] is False

        shifted_png = _make_png_bytes(width=32, height=32, fill=252, random_noise=False)
        d_shift = client.post("/monitoring/drift", files={"file": ("bright.png", shifted_png, "image/png")})
        assert d_shift.status_code == 200
        assert d_shift.json()["drift_detected"] is True
        assert d_shift.json()["severity"] == "DRIFT"

        # Invalid upload on drift endpoint -> 400
        d_bad = client.post("/monitoring/drift", files={"file": ("bad.bin", b"12345", "application/octet-stream")})
        assert d_bad.status_code == 400

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.headers["content-type"].startswith("text/plain")
        assert "srgan_api_requests_total" in metrics.text
        assert "srgan_inference_latency_ms" in metrics.text
        assert 'srgan_api_health{status="ok"} 1' in metrics.text
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
