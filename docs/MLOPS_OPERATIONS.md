# MLOps Operations

## Install and test

Use Python 3.11. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-api.txt flake8 black pytest
```

Run checks:

```powershell
flake8 src backend
black --check src backend
python -m pytest -v tests backend/tests
```

## Run the API

Place the existing pretrained generator at `checkpoints/srgan_generator_best.pt` and its matching manifest at `configs/production_model.json`. Start the API:

```powershell
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Swagger UI is at `http://localhost:8000/docs`; readiness is at `/health`. Send a multipart image to `POST /predict` with optional `output_format=png` or `jpeg`. JPEG, PNG, and WebP are supported up to 25 MB and 16 megapixels (4096 pixels maximum per side). The API returns an image body and size, latency, model, and drift headers.

## Docker and Compose

The Docker build excludes datasets, checkpoints, MLflow databases, and generated imagery. Compose mounts local checkpoints and logs and starts MLflow, the API, and React frontend:

```powershell
docker compose build
docker compose up
```

Open the frontend at `http://localhost:3000`, Swagger at `http://localhost:3000/api/docs`, and MLflow at `http://localhost:5000`. The frontend uses Nginx to proxy `/api/` to FastAPI. The backend image does not train or download model weights on startup.

## MLflow registry

Set `MLFLOW_TRACKING_URI` to the desired tracking store. The included registration script can import existing runs and artifacts without training:

```powershell
python scripts/register_existing_run_to_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The API reports the resolved model version at `/models/production`. To switch or roll back, promote the desired existing model version to Production (or update the `production` alias) with the MLflow client/registry utilities. Restart API workers after a switch because the loaded model is cached per process. Keep manifests and checkpoints paired so SHA-256 verification succeeds.

## CI, publishing, and monitoring

Pushes and pull requests run linting, tests, and API/frontend Docker builds in `.github/workflows/ci-tests.yml`. After the Docker build succeeds on a push, the publish job pushes API and frontend images to GHCR tagged with the full commit SHA. GitHub Actions must have package write access enabled for `GITHUB_TOKEN`. This publishes images only; it does not deploy to a server.

Prometheus-compatible metrics are exposed at `GET /metrics`: request totals by method/route/status, inference errors, readiness, and latency p50/p95/count. `/monitoring/latency` provides the JSON summary, and `/monitoring/drift` evaluates uploaded LR images. Existing PSNR, SSIM, LPIPS, and FID are available from `/metrics/evaluation`; they are based on the paired test set and are not computed for uploads without HR targets.
