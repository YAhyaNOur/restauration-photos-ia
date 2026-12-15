# MLOps Workflow Audit

Audited on 2026-12-15 on `feat/person2-mlops-workflow`, based on the checked out `person2-srgan-final` commit `c5293f3`.

## ALREADY IMPLEMENTED

- SRGAN and SRResNet inference code, trained checkpoints available in the local workspace, and preserved evaluation outputs under `results/metrics/`.
- Lazy model loading through `ProductionModelProvider`, manifest/checkpoint SHA-256 verification, and MLflow registry resolution in `src/models/production_model.py`.
- FastAPI endpoints for health, prediction, registry/model details, evaluation metrics, latency, drift, and result galleries. `/docs` is supplied by FastAPI.
- Pytest coverage for registry helpers, model-provider behavior, monitoring, and API success/failure paths. API tests use FastAPI `TestClient` and mocked prediction.
- GitHub Actions CI for Flake8, Black, Pytest, and API/frontend Docker build checks.
- Dockerfiles for API and React frontend, plus Compose services for MLflow, backend, and frontend. Nginx proxies `/api/` to FastAPI.
- DVC pipeline definitions, MLflow tracking/registry utilities, existing run exports, and local evaluation metrics for PSNR, SSIM, LPIPS, and FID.

## PARTIALLY IMPLEMENTED

- API upload decoding previously accepted any Pillow-decodable format and had no explicit request/image dimension bounds. The API now accepts JPEG, PNG, and WebP, rejects uploads above 25 MB, and caps dimensions at 4096 pixels per side and 16 megapixels total.
- Existing monitoring recorded inference latency and drift to JSONL but did not expose request/error counters. `/metrics` now exposes Prometheus text counters for requests and inference failures, an API/model readiness gauge, and latency p50/p95/count.
- `docker-compose.yml` already contained a local uncommitted MLflow port change to 5001 while publishing/checking port 5000. The mapping and health check now target container port 5001 while preserving host port 5000.
- Model loading and actual inference are supported by existing code and local checkpoint files. The repository excludes checkpoint files from Git and Docker build context; a deployment therefore needs the existing weight mounted at `checkpoints/`.
- CI already verified image builds but did not publish. A GHCR publishing job now runs after the Docker build job succeeds for push events and tags both API and frontend images with the commit SHA. It uses the Actions `GITHUB_TOKEN`; no external server deployment is configured.

## MISSING (NOW ADDED)

- Prometheus-compatible request/error/health/latency exposition: added at `GET /metrics`.
- Explicit image format, file size, and image dimension validation: added before prediction and drift processing.
- Successful-CI gated GHCR publishing: added as the `publish-ghcr` job in the existing CI workflow.
- Operational run instructions and this repository-specific implementation audit: added in `MLOPS_OPERATIONS.md` and this file.

## NEEDS IMPROVEMENT / LIMITATIONS

- CI cannot execute real-weight inference because trained `.pt` checkpoints are intentionally not committed. Mock inference covers API behavior; actual checkpoint loading/inference must be verified in an environment where the checkpoint exists.
- GHCR publication requires repository Actions settings to allow `GITHUB_TOKEN` package writes and a successful push-triggered CI run. It has not published an image from this local workspace.
- Model rollback is performed by switching the Production stage/alias in MLflow; deployment replicas need to restart or implement refresh to load the new model. The API currently lazy-loads and caches one model per process.
- PSNR, SSIM, LPIPS, and FID in the API are the existing test results from paired evaluation. The API does not compute these for user uploads because no corresponding HR ground truth exists.
- The current MLOps container serves a local SQLite MLflow store. A shared production tracking backend and artifact store require infrastructure configuration.

## Git safety

The working tree initially had a user-authored change in `docker-compose.yml` and an Office temporary file in `docs/`. The new branch was created from `person2-srgan-final` without discarding either. The Compose port mismatch was corrected in place; the Office temporary file was left untouched.
