"""FastAPI backend exposing Person 2 SRGAN super-resolution, MLflow registry, and monitoring."""

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
from threading import Lock
import time
from typing import Any, Callable, Dict, Optional

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from mlflow.tracking import MlflowClient
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_DIMENSION = 4096
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.model_provider import ProductionModelProvider, get_model_provider  # noqa: E402
from src.models.mlflow_registry import REGISTERED_MODEL_NAME, get_tracking_uri, resolve_registry_model  # noqa: E402
from src.monitoring.data_drift import DriftMonitor  # noqa: E402
from src.monitoring.latency import InferenceMonitor, summarize_latency  # noqa: E402
from src.monitoring.prediction_drift import PredictionDriftMonitor  # noqa: E402
from src.predict import predict as run_sr_predict  # noqa: E402


class LatencyRecordIn(BaseModel):
    """Optional payload to record a measured inference latency event."""

    latency_ms: float = Field(..., gt=0.0)
    input_width: int = Field(..., gt=0)
    input_height: int = Field(..., gt=0)
    device: str = "cpu"
    image_id: Optional[str] = None


def _decode_uploaded_image(raw_bytes: bytes) -> Image.Image:
    """Validate and decode raw uploaded bytes into an RGB PIL image."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 25 MB limit.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format not in SUPPORTED_IMAGE_FORMATS:
                raise HTTPException(status_code=415, detail="Supported image formats are JPEG, PNG, and WebP.")
            width, height = img.size
            if width < 1 or height < 1 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise HTTPException(status_code=413, detail="Image dimensions must not exceed 4096 × 4096.")
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image must contain no more than 16 megapixels.")
            img.load()
            return img.convert("RGB")
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the supported pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def create_app(
    provider: Optional[ProductionModelProvider] = None,
    predictor_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    request_log_path: str | Path = PROJECT_ROOT / "logs" / "api_requests.jsonl",
    latency_log_path: str | Path = PROJECT_ROOT / "logs" / "inference_latency.jsonl",
    drift_log_path: str | Path = PROJECT_ROOT / "logs" / "data_drift.jsonl",
    drift_profile_path: str | Path = PROJECT_ROOT / "results" / "metrics" / "reference_drift_profile.json",
    prediction_drift_log_path: str | Path = PROJECT_ROOT / "logs" / "prediction_drift.jsonl",
    prediction_drift_profile_path: str | Path = PROJECT_ROOT
    / "results"
    / "metrics"
    / "reference_prediction_drift_profile.json",
    tracking_uri: Optional[str] = None,
) -> FastAPI:
    """Build and configure the SRGAN FastAPI application."""
    app = FastAPI(
        title="Restauration Photos IA - SRGAN x4 API",
        description="Super-resolution x4 API backed by Person 2's Production SRGAN, MLflow Registry, and Monitoring.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Inference-Latency-Ms",
            "X-Input-Size",
            "X-Output-Size",
            "X-Model-Stage",
            "X-Model-Epoch",
            "X-Drift-Severity",
            "X-Prediction-Drift-Severity",
        ],
    )

    results_dir = PROJECT_ROOT / "results"
    if results_dir.exists():
        app.mount("/static/results", StaticFiles(directory=str(results_dir)), name="static_results")

    active_provider = provider or get_model_provider()
    app.state.provider = active_provider
    app.state.predictor_fn = predictor_fn
    app.state.cached_model = None
    app.state.cached_meta = None
    app.state.tracking_uri = tracking_uri
    app.state.request_log_path = Path(request_log_path)
    app.state.latency_log_path = Path(latency_log_path)
    app.state.drift_log_path = Path(drift_log_path)
    app.state.drift_profile_path = Path(drift_profile_path)
    app.state.prediction_drift_log_path = Path(prediction_drift_log_path)
    app.state.prediction_drift_monitor = PredictionDriftMonitor(
        reference_profile_path=prediction_drift_profile_path,
        log_path=app.state.prediction_drift_log_path,
    )
    app.state.latency_monitor = InferenceMonitor(log_path=app.state.latency_log_path)
    app.state.drift_monitor = DriftMonitor(
        reference_profile_path=app.state.drift_profile_path,
        log_path=app.state.drift_log_path,
    )
    app.state.request_metrics = {}
    app.state.inference_errors = 0
    app.state.metrics_lock = Lock()

    @app.middleware("http")
    async def collect_request_metrics(request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            status_code = 500
            raise
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            key = (request.method, path, str(status_code))
            with app.state.metrics_lock:
                app.state.request_metrics[key] = app.state.request_metrics.get(key, 0) + 1
            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "method": request.method,
                "route": path,
                "status_code": status_code,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            }
            try:
                app.state.request_log_path.parent.mkdir(parents=True, exist_ok=True)
                with app.state.request_log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
            except OSError:
                # Logging must not convert a successful API response into a failure.
                pass
        return response

    def _get_or_load_predictor() -> tuple[Callable[[Image.Image], Image.Image], Dict[str, Any]]:
        if app.state.predictor_fn is not None:
            meta = app.state.provider.get_metadata()
            return app.state.predictor_fn, meta

        if app.state.cached_model is None:
            model, meta = app.state.provider.load_model(device="cpu")
            app.state.cached_model = model
            app.state.cached_meta = meta

        def _predict(pil_img: Image.Image) -> Image.Image:
            return run_sr_predict(pil_img, app.state.cached_model, "cpu")

        return _predict, app.state.cached_meta

    @app.get("/health")
    def health():
        """API health check reporting Production model readiness."""
        try:
            _get_or_load_predictor()
            payload = app.state.provider.health_payload()
            payload["model_available"] = True
            payload["model_loaded"] = app.state.predictor_fn is not None or app.state.cached_model is not None
            return payload
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "degraded",
                    "model_available": False,
                    "model_loaded": False,
                    "detail": str(exc),
                },
            )

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        """Expose request, error, health, latency, and inference error counters."""
        with app.state.metrics_lock:
            entries = list(app.state.request_metrics.items())
            inference_errors = app.state.inference_errors
        lines = [
            "# HELP srgan_api_requests_total Total HTTP requests handled by route and status.",
            "# TYPE srgan_api_requests_total counter",
        ]
        for (method, path, status), count in sorted(entries):
            lines.append(f'srgan_api_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}')
        lines.extend(
            [
                "# HELP srgan_inference_errors_total Failed SRGAN inference requests.",
                "# TYPE srgan_inference_errors_total counter",
                f"srgan_inference_errors_total {inference_errors}",
            ]
        )
        try:
            _get_or_load_predictor()
            health_status = "ok" if app.state.provider.health_payload() else "degraded"
        except Exception:
            health_status = "degraded"
        lines.extend(
            [
                "# HELP srgan_api_health API model readiness (1=ready, 0=degraded).",
                "# TYPE srgan_api_health gauge",
                f'srgan_api_health{{status="{health_status}"}} {1 if health_status == "ok" else 0}',
            ]
        )
        latency = _compute_latency_summary()
        lines.extend(
            [
                "# HELP srgan_inference_latency_ms Inference latency summary in milliseconds.",
                "# TYPE srgan_inference_latency_ms summary",
                f'srgan_inference_latency_ms{{quantile="0.5"}} {latency.get("p50_ms") or 0}',
                f'srgan_inference_latency_ms{{quantile="0.95"}} {latency.get("p95_ms") or 0}',
                f'srgan_inference_latency_ms_count {latency.get("count", 0)}',
            ]
        )
        return "\n".join(lines) + "\n"

    @app.get("/models")
    def list_models() -> Dict[str, Any]:
        """List registered MLflow models and versions."""
        uri = get_tracking_uri(app.state.tracking_uri, db_path=PROJECT_ROOT / "mlflow.db")
        models_out = []
        try:
            client = MlflowClient(tracking_uri=uri)
            for rm in client.search_registered_models():
                versions = client.search_model_versions(f"name='{rm.name}'")
                models_out.append(
                    {
                        "name": rm.name,
                        "description": rm.description,
                        "versions": [
                            {
                                "version": str(v.version),
                                "stage": v.current_stage,
                                "run_id": v.run_id,
                                "tags": dict(v.tags or {}),
                            }
                            for v in sorted(versions, key=lambda item: int(item.version))
                        ],
                    }
                )
        except Exception as exc:
            return {"tracking_uri": uri, "registered_models": [], "warning": str(exc)}

        return {"tracking_uri": uri, "registered_models": models_out}

    @app.get("/models/production")
    def get_production_model() -> Dict[str, Any]:
        """Retrieve Production model details from MLflow Registry and verified local manifest."""
        uri = get_tracking_uri(app.state.tracking_uri, db_path=PROJECT_ROOT / "mlflow.db")
        registry_entry = None
        try:
            registry_entry = resolve_registry_model(
                model_name=REGISTERED_MODEL_NAME,
                stage_or_alias="Production",
                tracking_uri=uri,
            )
        except Exception:
            registry_entry = None

        try:
            meta = app.state.provider.get_metadata()
        except (FileNotFoundError, ValueError) as exc:
            if registry_entry is not None:
                return {"registry": registry_entry, "local_checkpoint_available": False, "detail": str(exc)}
            raise HTTPException(status_code=503, detail=f"Production model unavailable: {exc}") from exc

        return {
            **meta,
            "local_checkpoint_available": True,
            "registry": registry_entry,
        }

    @app.get("/metrics/evaluation")
    def get_evaluation_metrics() -> Dict[str, Any]:
        """Return verified Run 2 evaluation metrics, model comparison, and run metadata."""
        comp_path = PROJECT_ROOT / "results" / "metrics" / "comparison_report.json"
        csv_path = PROJECT_ROOT / "results" / "metrics" / "final_test_metrics.csv"
        run_info_path = PROJECT_ROOT / "configs" / "run_info.json"

        if not comp_path.exists():
            raise HTTPException(status_code=404, detail="Evaluation comparison_report.json not found.")

        comparison = json.loads(comp_path.read_text(encoding="utf-8"))
        table = []
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8") as f:
                table = list(csv.DictReader(f))
        run_info = json.loads(run_info_path.read_text(encoding="utf-8")) if run_info_path.exists() else {}

        return {
            "run_info": run_info,
            "comparison_report": comparison,
            "final_test_metrics": table,
        }

    @app.get("/results/gallery")
    def get_results_gallery() -> Dict[str, Any]:
        """List saved Run 2 visualizations, test comparisons, and LR sample presets."""
        vis_dir = PROJECT_ROOT / "results" / "visualizations"
        ex_dir = PROJECT_ROOT / "results" / "images" / "test_examples"
        lr_dir = PROJECT_ROOT / "results" / "images" / "lr"
        plots_dir = PROJECT_ROOT / "results" / "plots"

        def _urls(folder: Path, prefix: str) -> list[Dict[str, str]]:
            if not folder.exists():
                return []
            return [{"name": p.name, "url": f"/static/results/{prefix}/{p.name}"} for p in sorted(folder.glob("*.png"))]

        return {
            "visualizations": _urls(vis_dir, "visualizations"),
            "plots": _urls(plots_dir, "plots"),
            "test_examples": _urls(ex_dir, "images/test_examples"),
            "sample_lr_patches": _urls(lr_dir, "images/lr"),
        }

    @app.post("/predict")
    async def predict_image(
        file: UploadFile = File(...),
        output_format: str = Query("png", pattern="^(png|jpeg)$"),
    ) -> StreamingResponse:
        """Super-resolve an uploaded LR image (x4) using the Production SRGAN model."""
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        lr_image = _decode_uploaded_image(raw_bytes)

        try:
            predict_callable, meta = _get_or_load_predictor()
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=f"Production model unavailable: {exc}") from exc

        drift_severity = "UNAVAILABLE"
        if app.state.drift_profile_path.exists():
            try:
                drift_res = app.state.drift_monitor.evaluate_image(
                    lr_image,
                    sample_id=file.filename or "upload",
                    persist=True,
                )
                drift_severity = drift_res["severity"]
            except Exception:
                drift_severity = "ERROR"

        try:
            with app.state.latency_monitor.track(
                input_size=lr_image.size,
                device="cpu",
                image_id=file.filename,
                persist=True,
            ):
                sr_image = predict_callable(lr_image)
        except Exception as exc:
            with app.state.metrics_lock:
                app.state.inference_errors += 1
            raise HTTPException(status_code=500, detail=f"Super-resolution inference failed: {exc}") from exc

        latest_rec = app.state.latency_monitor.records[-1]
        try:
            prediction_drift = app.state.prediction_drift_monitor.evaluate_image(
                sr_image,
                sample_id=file.filename or "prediction",
            )
            prediction_drift_severity = prediction_drift["severity"]
        except Exception:
            prediction_drift_severity = "ERROR"
        buf = io.BytesIO()
        pil_fmt = "PNG" if output_format == "png" else "JPEG"
        sr_image.save(buf, format=pil_fmt)
        buf.seek(0)

        headers = {
            "X-Inference-Latency-Ms": f"{latest_rec.latency_ms:.3f}",
            "X-Input-Size": f"{lr_image.width}x{lr_image.height}",
            "X-Output-Size": f"{sr_image.width}x{sr_image.height}",
            "X-Model-Stage": str(meta.get("stage", "Production")),
            "X-Model-Epoch": str(meta.get("epoch", 18)),
            "X-Drift-Severity": drift_severity,
            "X-Prediction-Drift-Severity": prediction_drift_severity,
        }
        return StreamingResponse(buf, media_type=f"image/{output_format}", headers=headers)

    def _compute_latency_summary() -> Dict[str, Any]:
        persisted = InferenceMonitor.load_jsonl(app.state.latency_log_path)
        records = persisted if persisted else app.state.latency_monitor.records
        return summarize_latency(records)

    @app.get("/monitoring/latency")
    def get_latency_summary() -> Dict[str, Any]:
        """Return aggregated inference latency and SLA breach statistics."""
        return {"summary": _compute_latency_summary()}

    @app.post("/monitoring/latency")
    def post_latency_monitoring(payload: Optional[LatencyRecordIn] = Body(default=None)) -> Dict[str, Any]:
        """Record an inference latency observation (if provided) and return latency metrics."""
        recorded = None
        if payload is not None:
            rec = app.state.latency_monitor.record(
                latency_ms=payload.latency_ms,
                input_size=(payload.input_width, payload.input_height),
                device=payload.device,
                image_id=payload.image_id,
                persist=True,
            )
            recorded = rec.to_dict()
        return {"recorded": recorded, "summary": _compute_latency_summary()}

    @app.post("/monitoring/drift")
    async def check_image_drift(file: UploadFile = File(...)) -> Dict[str, Any]:
        """Evaluate input data drift for an uploaded LR image against the DIV2K reference profile."""
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        lr_image = _decode_uploaded_image(raw_bytes)
        try:
            report = app.state.drift_monitor.evaluate_image(
                lr_image,
                sample_id=file.filename or "upload",
                persist=True,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"Reference drift profile missing: {exc}") from exc
        return report

    @app.get("/monitoring/prediction-drift")
    def get_prediction_drift_summary() -> Dict[str, Any]:
        """Return SR-output distribution status, not ground-truth model quality."""
        return app.state.prediction_drift_monitor.summary()

    return app


app = create_app()
