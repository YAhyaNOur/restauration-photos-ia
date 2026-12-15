# Final Cahier des Charges compliance audit

**Audit date:** 2026-12-15
**Repository:** `C:\Users\nasri\OneDrive\Desktop\Person2_SRGAN\git_branch_repo`
**Branch:** `feat/person2-mlops-workflow`

## Scope and evidence limits

The teacher-issued Cahier des Charges is now available in the user-provided
attachment, titled “Cahier des Charges — Projet MLOps” and naming Sonia Gharsalli
as the instructor. The matrix below maps its stated project stages, deliverables,
and evaluation criteria. The repository was audited at commit
`a6afafa988f6c3df313b0e986b5ead6af8ac64ed` on the same branch that was pushed to
the existing GitHub remote.

No training, DVC pull/reproduction, dataset download, expensive metric
recalculation, MLflow production promotion, or container startup was performed.
Existing SRResNet/SRGAN checkpoints and model weights were not modified. The
implementation commit was pushed to `feat/person2-mlops-workflow`; the report
correction in this working tree is separate and has not been committed or pushed.

## Traceability to the official Cahier des Charges

| Official requirement (page/section) | Repository evidence | Evidence from this audit | Status |
|---|---|---|---|
| Business problem and success metrics (p.1, cadrage) | SRGAN x4 photo restoration on DIV2K; paired PSNR, SSIM, LPIPS and FID are stored. No service-level/business acceptance target is defined. | README and existing metrics report inspected; metrics were not recomputed. | **PARTIALLY IMPLEMENTED** |
| Data collection and inventory (p.1) | DIV2K data is represented by `data/raw.dvc`; data access is remote through DVC. HR directories are absent locally. | Pointer and path checks; no pull/download. | **PARTIALLY IMPLEMENTED** |
| Development environment and standard Git structure (p.1) | `src/`, `tests/`, `notebooks/`, `configs/`, `README.md`, `.gitignore`, Git branches and CI workflow are present. | Repository structure inspected; local tests and lint executed. | **IMPLEMENTED AND TESTED** for repository structure and local checks. |
| Exploratory data analysis (EDA) (p.2) | Notebooks include training and a results/monitoring explorer. No dedicated dataset EDA artifact was identified. | Notebook filenames and Markdown headings inspected; notebooks were not executed. | **PARTIALLY IMPLEMENTED** |
| Reproducible feature engineering/preprocessing (p.2) | Existing split and LR-degradation scripts/stages are parameterized in DVC. This image task does not use conventional tabular feature engineering. | DVC YAML and params parsed; no stages executed. | **PARTIALLY IMPLEMENTED**: preprocessing is defined; execution/reproduction is blocked. |
| DVC versioning for data and artifacts; remote configured (p.2) | `data/raw.dvc`, tracked `dvc.lock`, `.dvc/config`, and `dvc.yaml` exist; stages declare outputs and metrics. However, locked `train` and `train_srgan` parameters differ from current `params.yaml`. | Static tests passed. A read-only comparison found the lock records SRResNet `batch_size=4, epochs=10, num_workers=0, repeat=8`, versus current `8, 20, 2, 4`; it records SRGAN `epochs=50`, `content_loss_weight=1.0`, and other settings that differ from current `params.yaml`. `dvc dag` failed with Windows cache `WinError 5`; remote was not contacted. | **PARTIALLY IMPLEMENTED**: DVC metadata/remote are present, but lock freshness and remote/data restoration are unresolved. |
| Versioned experimentation notebooks (p.2) | SRGAN training and results/monitoring notebooks are present in Git. | Notebook listing inspected; no notebook executed. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED** |
| Baselines, MLflow tracking/comparison and model registry (p.2) | SRResNet/SRGAN baseline code, MLflow logging and registry Staging/Production code exist; explicit promotion guards are tested. | Full local test suite passed using temporary tracking stores; real MLflow store was not inspected. | **IMPLEMENTED AND TESTED** in isolated tests; real tracking state unverified. |
| Evaluation metrics and cross-validation (p.2) | PSNR/SSIM/LPIPS/FID evaluation artifacts exist. The project uses a fixed paired DIV2K split; no K-fold/cross-validation implementation was identified. | Stored reports and split config inspected; no evaluation run. | **PARTIALLY IMPLEMENTED**; the cross-validation item is absent and needs instructor/team justification for this fixed benchmark. |
| DVC training pipeline preprocessing → training → evaluation; `params.yaml` (p.2) | Seven DVC stages cover split, degradation, SRResNet/SRGAN training and evaluation; `params.yaml` exists. The tracked lock does not match current training parameters, so the declared pipeline is not currently proven reproducible. | YAML/static tests verified declarations. Lock-vs-params comparison found the discrepancies above; `dvc dag` could not run due cache permissions. | **PARTIALLY IMPLEMENTED** |
| Training Dockerfile and ML component unit tests (p.2) | `Dockerfile.training` and tests for registry, model resolution, API, monitoring and orchestration are present. The trainer does not isolate candidate checkpoint outputs. | Static Docker/Compose test and 30-test suite passed; Docker image not built locally. | **PARTIALLY IMPLEMENTED**: image config exists; isolated training and some direct data/model-component coverage remain incomplete. |
| FastAPI inference, optimized image, integration tests, Swagger/OpenAPI (p.2) | Dedicated `Dockerfile.inference`; `/predict`, validation/errors, `/docs`, `/openapi.json`, latency headers/logging and TestClient tests. | API tests passed with mocked inference; Compose config passed; Docker daemon unavailable. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED** |
| Prefect/Airflow orchestration, scheduling, flow dependencies, retries/errors, periodic retraining and new-data ingestion (p.3) | Prefect validation/evaluation flows, retry metadata, paused weekly deployment and manual DVC request-validation flow exist. No fetch/retraining task is enabled. | Static/YAML and fixture tests passed; Prefect package/server/worker not installed or run. | **PARTIALLY IMPLEMENTED**: safe orchestration config exists; deployed schedule, actual ingestion and retraining are not implemented/runtime-verified. |
| CI on pushes and CD to staging then production (p.3) | GitHub Actions config covers all branch pushes and PRs, quality tests and Docker builds. GHCR publishing is main-only after quality/build. No staging/prod deploy job or target exists. | Workflow parsed and local equivalent checks passed; no remote Actions run or publish. | **PARTIALLY IMPLEMENTED**: CI/publishing configuration exists; CD deployment is missing. |
| CT triggered by new data or metric degradation and dev/staging/prod environments (p.3) | CT workflow validates requests and has a GitHub Environment name; it deliberately has no training step. Separate deploy environments/reviewers are not configured in repository code. | CT fixture/static tests passed; GitHub settings were not inspectable; no training performed. | **PARTIALLY IMPLEMENTED**: request/approval boundary only; automatic CT and environment separation are missing. |
| Deployment, Docker registry and rollback (p.3) | Compose and GHCR publication config exist; deployment target and automated rollback do not. A manual rollback procedure is documented. | Compose config passed. Docker daemon and GitHub package/deployment settings not verified. | **PARTIALLY IMPLEMENTED** |
| Structured prediction/error logging, production performance monitoring, drift, alerts and retraining procedure (p.3) | Structured request/inference/input-drift logs; Prometheus/Grafana and alert rules; input drift uses an LR reference. Output feature logging exists but no approved SR-output baseline exists. Online accuracy has no ground-truth labels. | Unit/API/config tests passed; Compose runtime and alerts unavailable; prediction scoring tested only with temporary fixtures. | **PARTIALLY IMPLEMENTED**; production service monitoring is unverified; live quality measurement is **NOT APPLICABLE** without paired labels. |
| EvidentlyAI/Alibi Detect examples (p.3) | Neither library is installed; lightweight project-specific image statistics/PSI are used. | Dependency presence checked. | **NOT APPLICABLE** as named examples are recommendations; drift capability exists without them. |
| Repository, README, CI and unit/integration test deliverables (p.4) | Structured repository, updated README, CI configuration, API/registry/monitoring/CT/Prefect tests. | 30 tests passed; Flake8 and Black passed; GitHub Actions itself was not run. | **IMPLEMENTED AND TESTED** locally; remote CI execution unverified. |
| Complete MLOps pipeline deliverable (p.4) | DVC/MLflow/API/Compose/Prefect/CI/monitoring pieces are configured, with the specific execution gaps above. | Static/local evidence only for current host; no DVC/Docker/Prefect runtime. | **PARTIALLY IMPLEMENTED**; not a fully reproducible/live deployed pipeline yet. |
| Reproducibility: team/instructor can rerun from zero with one command (p.5) | DVC stages and lock exist, but current params differ from the lock and HR data/cache are unavailable. Reproducing can execute training stages and write checkpoints. | Lock/params comparison and failed `dvc dag`; no reproduction attempted. | **MISSING / BLOCKED** until lock provenance, DVC access and checkpoint-safe execution are reconciled. |
| Architecture, deployment guide, Swagger docs, monitoring/performance report (p.4) | Architecture and service guides, FastAPI OpenAPI, stored historical result reports, final compliance audit. | Documentation and API OpenAPI tests inspected/passed. | **IMPLEMENTED** as documentation/config; service behavior is not runtime-verified. |
| 10-minute live end-to-end demo: ingestion → training → deployment → prediction → monitoring (p.4) | 10-minute safe demo guide exists, but intentionally does not run DVC ingestion, training, deployment or new model evaluation. | Guide inspected; services unavailable on this host. | **PARTIALLY IMPLEMENTED**: demo procedure exists; the requested live end-to-end execution cannot currently be demonstrated from this environment. |
| Slides: architecture, choices, results, MLflow UI and Prefect/Airflow UI (p.4) | French 16-slide Markdown outline covers these topics. Existing PowerPoint is 10 slides; no runtime screenshots/UI evidence is claimed. | Markdown outline reviewed; PPTX slide count inspected. | **PARTIALLY IMPLEMENTED**: outline exists, but a matching 16-slide PowerPoint and live UI evidence remain. |
| Evaluation criteria: production function, MLOps practices, code/tests/docs, presentation (p.5) | API behavior is tested with mocks; MLOps safeguards/configuration and docs are present; runtime/CD/presentation gaps remain. | Local test/lint/format/Compose config evidence; no production deployment. | **PARTIALLY IMPLEMENTED** overall; production functionality and presentation must be verified live. |

## Requirement-by-requirement status

| Requirement | Existing implementation and changes | Test or inspection evidence | Final status |
|---|---|---|---|
| Preserve existing models, weights, datasets, MLflow history and Production pointer | Registry code now centralizes the official name and requires the existing metric gate plus explicit approval. Docker backfill registers to Staging. Test registries use temporary SQLite/artifact locations. No real tracking store was opened. | Final pytest suite; Git status path checks show no weight/checkpoint/data files modified. | **IMPLEMENTED AND TESTED** for code guards; real registry contents were not inspected. |
| Official MLflow name and guarded promotion | `SR_SuperResolution_Generator`; missing incumbent/metrics deny promotion; CLI default is status; Production transition requires `--approve-production`. | `tests/test_mlflow_registry.py`, `tests/test_mlops.py`, `backend/tests/test_api.py` in full suite. | **IMPLEMENTED AND TESTED** in temporary registries. |
| DVC pipeline stages and params | Existing `dvc.yaml` has `split`, `degrade_train`, `degrade_valid`, `train`, `evaluate`, `train_srgan`, `evaluate_srgan`; `params.yaml` contains the configured sections and tracked `dvc.lock` exists. The lock values are stale versus current training params. | Static stage/param test passed; lock-vs-params comparison found mismatches. `dvc dag` was attempted and blocked by Windows cache access denial. | **PARTIALLY IMPLEMENTED**: declarations exist but lock freshness and runnable graph remain unresolved. |
| DVC data availability and reproducibility | Dataset pointer and remote are configured; DIV2K HR directories are absent locally. | `Test-Path` checks; `dvc dag` exited 255 with `[WinError 5] Access denied` on the shared cache. No pull/repro attempted. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED**; full reproduction is unverified. |
| DVC reproducibility documentation | `docs/DVC_GUIDE.md` now names all seven stages, remote, missing data/cache limitation, and safe maintainer procedure. | Documentation review; static DVC config test. | **IMPLEMENTED AND TESTED** by local parsing only. |
| Dedicated training Dockerfile | Added `Dockerfile.training`; it uses existing project requirements and its safe default only displays `train_srgan` help. Optional Compose profile mounts data/checkpoints/logs read-only. Current trainer still hardcodes checkpoint output paths. | Static Compose/Dockerfile test; Compose config validation. Docker build could not run locally. | **PARTIALLY IMPLEMENTED**: image definition exists; safe candidate training is not runnable until output isolation is implemented. |
| Dedicated optimized inference Dockerfile | Added `Dockerfile.inference` using API-only requirements; backend Compose service uses it. MLflow keeps the original `Dockerfile`. | Static CI config test; Compose config validation. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED**; image build not run locally. |
| Non-root Docker execution | Not enabled because existing bind-mounted checkpoint and log permissions are platform-dependent and the API must append logs. | Docker host unavailable; bind-mount behavior not verified. | **PARTIALLY IMPLEMENTED / DEFERRED**: root remains the safer compatibility setting in this environment. |
| Docker Compose services and health checks | Default MLflow/API/frontend remain. Optional orchestration/monitoring/training profiles are configured; named MLflow volume is preserved. | `docker compose config --quiet` exit 0. Docker daemon unavailable. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED**. |
| FastAPI endpoints, validation, errors, OpenAPI | Existing `/health`, `/predict`, model/evaluation/gallery, latency and input-drift endpoints remain. Swagger/OpenAPI are available at `/docs` and `/openapi.json`. API request validation and failures are covered. | FastAPI `TestClient` API tests, including new OpenAPI assertions, in full suite. | **IMPLEMENTED AND TESTED** with mocked inference. Real checkpoint inference is not verified. |
| Structured request/prediction/latency logging | Added JSONL request events containing method, route template, status and duration. Existing inference latency/input drift logs remain. Added output-feature logging that does not persist generated image bytes. | API tests assert request/prediction records in temporary files. | **IMPLEMENTED AND TESTED** with temporary test paths. |
| Input drift detection | Existing lightweight PSI/statistics monitor compares uploaded LR inputs to the existing LR reference profile. | Existing drift tests and API endpoint tests. | **IMPLEMENTED AND TESTED** on generated fixtures; no user data or dataset was used. |
| Prediction drift detection | Added SR output summary features and optional scoring against a separate `reference_prediction_drift_profile.json`. No SR-output reference profile exists; status is `UNAVAILABLE` until the team supplies a reviewed modality-matched baseline. | Unit tests cover missing baseline and a temporary fixture baseline; API tests check unavailable status. | **PARTIALLY IMPLEMENTED**; no production prediction reference profile or live scoring. |
| Model performance monitoring | Existing PSNR/SSIM/LPIPS/FID evaluation is offline and needs paired ground truth. No online ground-truth labels are collected. Historical results were not recalculated. | Existing stored reports were preserved; no live quality metrics were created. | **NOT APPLICABLE** to unlabeled live uploads; offline historical evaluation remains available. |
| Prometheus metrics and Grafana dashboard | Existing `/metrics` is scraped. Dashboard uses only readiness, request, error and latency metrics. Alert rules cover scrape failure, API unhealthy state and p95 latency over the existing 2,000 ms SLA. | Monitoring static tests and Compose config validation. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED**; no Alertmanager receiver, so notifications are not configured. |
| EvidentlyAI / Alibi Detect assessment | Neither package is installed. Existing project-specific image statistics/PSI cover input drift; prediction drift uses the same lightweight method with its own baseline path. | `importlib.util.find_spec` inspection. | **NOT APPLICABLE** to current implementation; no additional dependency needed. |
| Prefect tasks, flow dependencies, retries, error/log status | Existing DVC validation/evaluation tasks retained. Validation now has two retries; evaluation has no retry to avoid repeated expensive evaluation. Added data-change request validation flow; it never fetches or reproduces DVC. | `tests/test_prefect_flow.py` and DVC static test use temporary fixtures. | **IMPLEMENTED AND TESTED** at helper/flow level; Prefect runtime absent. |
| Prefect schedule and monitoring UI | Added `prefect.yaml` with a weekly validation schedule initially paused, process work pool name, and manual data-request deployment. | YAML parsing and static tests. Prefect package and server were not available. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED**. The schedule is not deployed or enabled. |
| New-data ingestion workflow | Prefect flow validates DVC pointer and local prerequisite state only. It does not pull data. | Fixture test; no DVC side effect. | **PARTIALLY IMPLEMENTED**: request validation exists; ingestion remains an explicit maintainer action. |
| Safe CT request and approval | GitHub CT workflow validates configuration/data/output path and optionally requires the `ct-training-approval` Environment. It deliberately contains no training step. Required reviewers are external GitHub settings. | `tests/test_ct_validation.py`, `tests/test_ci_config.py`; workflow YAML parsed. | **PARTIALLY IMPLEMENTED**: request/approval boundary configured; actual training, candidate evaluation and automated registration are absent because current trainer cannot isolate outputs. |
| CI for pushes, PRs, lint, tests, Docker builds | CI now triggers on all branch pushes and PRs; jobs lint, test, validate YAML/Compose and build MLflow, inference, training and frontend images. | Workflow syntax/config tests; local equivalents for tests/lint/format/Compose passed. GitHub Actions was not run. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED** on GitHub. |
| CD and GHCR publishing | Publish job is limited to push on `main` and depends on Docker build, which depends on quality. Uses GitHub `GITHUB_TOKEN`, with package-write permission. | Static CI tests verify conditions and dependency chain. No secrets printed. | **IMPLEMENTED BUT NOT RUNTIME-VERIFIED**; repository package settings and published image not checked. |
| Staging/production environment separation | MLflow stages exist; no separate API deployments, Compose environment files, deployment targets, or GitHub Environment reviewer settings were found/configured. | Repository file/config inspection only; remote GitHub settings inaccessible here. | **MISSING** as deploy environments; manual prerequisites documented. |
| Rollback | Added manual rollback procedure to `docs/CI_CD_GUIDE.md`; no automated rollback command. Existing candidate promotion gate is not an incident rollback policy. | Documentation review; no pointer mutation or rollback test performed. | **PARTIALLY IMPLEMENTED**: procedure documented; not automated or runtime-tested. |
| Project documentation | README and architecture, workflow, Prefect, monitoring, registry, DVC, Docker, CI/CD, CT and demo guides updated. | Read-through and link/config inspection. | **IMPLEMENTED**; deployment/runtime limitations are stated. |
| Academic presentation | Updated the 16-slide French Markdown outline and speaker guidance for Swagger, Prefect schedule, drift, deployment, rollback and limitations. Existing `docs/SRGAN_vs_SRResNet_Presentation.pptx` has 10 slides and was preserved. | `python-pptx` count returned 10; outline reviewed. | **PARTIALLY IMPLEMENTED**: 16-slide outline exists; there is not a matching 16-slide PPTX. |

## Commands and results

| Command/check | Result |
|---|---|
| `python -m pytest -q tests backend/tests` | **30 passed, 6 warnings** in the final run. Warnings are MLflow/SQLAlchemy deprecations. |
| `python -m flake8 src backend` | Passed, exit 0. |
| `python -m black --check src backend tests backend/tests` | Passed, 38 files unchanged. |
| `docker compose config --quiet` | Passed, exit 0. |
| Parse workflow, Prefect and Prometheus YAML | Passed, 5 YAML documents parsed. |
| `git diff --check` | Passed, exit 0; Git emitted line-ending normalization notices only. |
| `dvc dag` | Not verified; failed with Windows `[WinError 5] Access denied` on the configured shared cache. |
| `docker info` | Not verified; permission denied connecting to Docker Desktop named pipe `npipe:////./pipe/dockerDesktopLinuxEngine`. |
| Prefect package/server and GitHub Actions runs | Not available/executed. |

## Docker service state and URLs

No containers were started. Compose declares MLflow at `http://localhost:5000`, API
at `http://localhost:8000`, frontend at `http://localhost:3000`, Prefect at
`http://localhost:4200`, Prometheus at `http://localhost:9090`, and Grafana at
`http://localhost:3001`; these URLs are configuration values, not health-check
results from this audit.

## Remaining manual actions

1. Reconcile stale `dvc.lock` training parameters against the intended existing
   artifacts. Restore safe access to the DVC cache and authorized Google Drive
   credentials, then inspect DVC status/graph. Do not run `dvc repro` until owners
   have protected checkpoint outputs and explicitly approved any training stages.
2. Ask the instructor/team whether cross-validation is expected for this fixed
   benchmark; if required, design it without leaking patches across splits.
3. Add isolated output paths to the SRGAN trainer before any approved candidate
   training. Keep existing checkpoint paths protected.
4. Install Prefect in the intended worker environment, start the server/worker,
   deploy definitions, inspect flow states, and enable the weekly schedule only
   after review.
5. Build and run the Compose stack on a host with Docker access; verify API,
   frontend, MLflow, Prefect, Prometheus and Grafana health/connectivity.
6. Create and review a separate SR-output drift baseline before enabling prediction
   drift scoring. Do not use LR inputs as the output baseline.
7. Configure GitHub Environment reviewers and GHCR package-write settings in GitHub;
   run Actions and verify the main-only publishing behavior.
8. Provision actual staging/production deployment targets and protected approvals;
   validate the documented rollback procedure before relying on it.
9. If the presentation must be delivered as PowerPoint, create a separate 16-slide
   deck from the Markdown outline; the existing 10-slide deck was not overwritten.

## Git safety

The implementation was committed as
`a6afafa988f6c3df313b0e986b5ead6af8ac64ed` and pushed to the existing
`feat/person2-mlops-workflow` branch. The remote branch SHA was verified to match.
This audit correction is the only current local modification and has not been
committed or pushed. No merge to `main`, force push, reset, clean, or branch switch
was performed.

## Implementation commit inventory

The 46 implementation files below are included in commit
`a6afafa988f6c3df313b0e986b5ead6af8ac64ed` (15 modified and 31 added):

**Modified in the implementation commit (15):**

- `.github/workflows/ci-tests.yml`
- `README.md`
- `backend/app/main.py`
- `backend/tests/test_api.py`
- `docker-compose.yml`
- `scripts/register_existing_run_to_mlflow.py`
- `src/mlops/production_model.py`
- `src/mlops/registry.py`
- `src/mlops/run_mlops.py`
- `src/models/log_baseline_to_mlflow.py`
- `src/models/log_srgan_to_mlflow.py`
- `src/models/mlflow_registry.py`
- `tests/test_mlflow_registry.py`
- `tests/test_mlops.py`
- `tests/test_monitoring.py`

**Added in the implementation commit (31):**

- `.github/workflows/ct-request.yml`
- `Dockerfile.inference`
- `Dockerfile.training`
- `docs/CI_CD_GUIDE.md`
- `docs/CT_GUIDE.md`
- `docs/DOCKER_GUIDE.md`
- `docs/DVC_GUIDE.md`
- `docs/FINAL_CAHIER_DES_CHARGES_AUDIT.md`
- `docs/FINAL_DEMO_GUIDE.md`
- `docs/FINAL_PROJECT_AUDIT.md`
- `docs/MLFLOW_MODEL_REGISTRY.md`
- `docs/MLOPS_WORKFLOW.md`
- `docs/MONITORING_GUIDE.md`
- `docs/PREFECT_GUIDE.md`
- `docs/PROJECT_ARCHITECTURE.md`
- `monitoring/grafana/dashboards/srgan-monitoring.json`
- `monitoring/grafana/provisioning/dashboards/dashboard.yml`
- `monitoring/grafana/provisioning/datasources/prometheus.yml`
- `monitoring/prometheus/alerts.yml`
- `monitoring/prometheus/prometheus.yml`
- `prefect.yaml`
- `presentation/SRGAN_MLOPS_16_SLIDES_FR.md`
- `requirements-orchestration.txt`
- `scripts/validate_ct_request.py`
- `src/monitoring/prediction_drift.py`
- `src/orchestration/__init__.py`
- `src/orchestration/prefect_flow.py`
- `tests/test_ci_config.py`
- `tests/test_ct_validation.py`
- `tests/test_monitoring_config.py`
- `tests/test_prefect_flow.py`

At the implementation commit review, no staged weights, datasets, credentials, or temporary build/test files were included. The credential contents were not opened. The secret-pattern scan found no key/token literals; GHCR configuration refers only to GitHub's `secrets.GITHUB_TOKEN` expression.
