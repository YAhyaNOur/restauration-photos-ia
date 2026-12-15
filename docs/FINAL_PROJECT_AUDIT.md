# Final Project Audit — SRGAN Photo Restoration & MLOps

**Audit date:** 2026-12-15
**Branch:** `feat/person2-mlops-workflow`
**Audited commit:** `036222ae4effc4d8d11b7a99afcf5d18d7dc7f2e`
**Scope:** repository inspection and checks that do not train models, alter checkpoints, fetch datasets, or push changes.

Status labels distinguish code presence from execution evidence: **Verified** means inspected or run successfully here; **Partial** means code exists but operation is not fully configured or verified; **Missing** means no implementation was found.

## Executive summary

The repository already contains the complete photo-restoration application path: SRResNet/SRGAN, pretrained checkpoints, FastAPI, React, Docker Compose, DVC stages, MLflow helpers, basic monitoring, CI, and GHCR publishing configuration. The application, API/MLflow Compose services, frontend proxy, and the 11 local tests have been exercised in this workspace.

Prefect is absent. Prometheus scraping and Grafana are absent; the API has a custom Prometheus-text `/metrics` endpoint but no Prometheus or Grafana service/dashboard. DVC declares seven stages, but this workspace does not contain the DIV2K HR data and `dvc dag` could not run because DVC could not access its configured Windows cache directory. Most importantly, two separate MLOps/registry implementations coexist and use different registered model names and production pointers. Reconcile those before building a new orchestration layer.

## Component audit

| Component | Status | Evidence and limits |
|---|---|---|
| Person 1 baseline | **Verified in source** | `src/models/srresnet.py`, `src/models/train.py`, `src/models/evaluate.py`; baseline checkpoint is present locally. Person 1’s data/model lineage is also described under `third_party_person1/`. No weights were modified. |
| Person 2 SRGAN | **Verified in source** | `src/models/train_srgan.py`, `src/models/discriminator.py`, and `src/models/evaluate_srgan.py`; training code selects by validation LPIPS by default. No training was run. |
| Pretrained checkpoints | **Present and checksum checked** | `srgan_generator_best.pt`, `srgan_last.pt`, and `srresnet_best.pt` exist under `checkpoints/`. The SRGAN best generator SHA-256 matches the production manifest: `134dd682b1350755f5e5f130800f7b6d1e27b00cb989f5aa2891af3db7cdf307`. Files are ignored by Git. |
| Dataset and DVC | **Partial** | `dvc.yaml` declares split, train/valid degradation, SRResNet train/evaluate, and SRGAN train/evaluate stages. `.dvc/config` declares a Google Drive remote. `data/raw/DIV2K_train_HR` and `data/raw/DIV2K_valid_HR` are absent locally. `dvc dag` failed with Windows access denied under `C:\ProgramData\iterative\dvc\Cache\repo\...`; the DAG has therefore not been runtime-verified in this environment. |
| Evaluation metrics | **Implementation inspected; stored results present** | The evaluator uses paired LR/HR patches, computes PSNR and Gaussian-window SSIM, LPIPS with AlexNet, and TorchMetrics FID with 2048 features. Stored CSV/JSON results report 400 test crops. Metrics were not recomputed in this audit. FID on this sample count has high variance and should be presented with that limitation. |
| FastAPI | **Verified** | `backend/app/main.py` exposes health, prediction, model/registry, evaluation, latency, drift, gallery, and Prometheus-text metrics routes. It validates uploads and lazily loads the existing Production checkpoint. TestClient coverage is in `backend/tests/test_api.py`. |
| React frontend | **Verified** | `frontend/src/` contains restoration, evaluation/gallery, registry, and monitoring views; `frontend/src/api.js` calls FastAPI. Nginx proxies `/api/` and `/static/`. The frontend image was built from a clean temporary context outside OneDrive due Windows reparse points. |
| Docker Compose | **Verified in prior execution** | `docker-compose.yml` contains MLflow, FastAPI, and frontend. Compose configuration validated; all three services ran; MLflow and backend health checks became healthy; frontend, `/api/health`, `/api/metrics`, and backend-to-MLflow connectivity returned HTTP 200 from inside containers. Containers were stopped without deleting the named MLflow volume. |
| MLflow tracking/registry | **Partial; conflicting implementations** | `src/models/mlflow_registry.py` and `src/mlops/registry.py` implement separate lifecycle paths. They use `SR_SuperResolution_Generator` versus `SuperResolution_X4`, respectively, and different production metadata conventions. Both have tests and helper code; choose a single authoritative path before wiring orchestration or rewriting a production pointer. Existing MLflow runs/versions must remain untouched. |
| Model selection / Champion | **Partial** | `src/mlops/registry.py` contains a promotion gate that requires improved LPIPS and FID while bounding PSNR loss. `src/models/mlflow_registry.py` also offers direct stage transitions. The repo manifest says SRGAN v6 is Production, while the separate gate’s documented intent compares SRGAN against SRResNet. These policies are not unified. Stored results show SRGAN improves LPIPS/FID and trails SRResNet on PSNR/SSIM; no new metric claim was generated. |
| Monitoring | **Partial** | `src/monitoring/latency.py` records latency summaries; `src/monitoring/data_drift.py` implements input-image drift against a reference profile; `/metrics` exposes request/error/health/latency in Prometheus text. There is no Prometheus scrape configuration/service, Grafana service/dashboard, or container resource monitoring. Input drift is not ground-truth model-quality drift. |
| Prefect orchestration | **Missing** | No Prefect dependency, flow, task, deployment, worker, or UI service was found in source, requirements, or Compose. DVC is the existing offline pipeline definition; Docker Compose is the existing online service orchestrator. Neither provides Prefect task run history/state UI. |
| GitHub Actions CI/CD | **Partial; config present** | `.github/workflows/ci-tests.yml` runs Flake8, Black, pytest and API/frontend Docker build checks; a push-only GHCR job depends on the Docker build job and uses `GITHUB_TOKEN` with `packages: write`. The workflow has not been executed against the latest merge commit in this audit. YAML validation and security/dependency/secret scans, Compose config checks, coverage, job summaries, and untrusted-PR publishing protections beyond the push-only condition are not present. |
| Presentation and defense materials | **Partial** | An existing SRGAN/SRResNet presentation and several reports exist. The requested exactly-16-slide French defense deck and oral script were not found at `presentation/SRGAN_MLOPS_Defense.pptx` / `presentation/ORAL_DEFENSE_SCRIPT.md`. Team member, institution, and supervisor names are not established in repository evidence. |

## Verification performed

- Current branch and clean status checked before audit; branch was `feat/person2-mlops-workflow` at `036222a` tracking its remote.
- Complete relevant source/config inventory inspected. The two attached master-prompt files are byte-identical.
- `python -m pytest -v tests backend/tests`: **11 passed** after the merge-conflict resolution test adjustment; 3 MLflow/SQLAlchemy deprecation warnings.
- `flake8 src backend`: **passed**.
- `black --check src backend`: **passed**, 26 files unchanged.
- `git diff --cached --check`: passed during merge resolution; working tree is clean at the audited commit before this report is added.
- Docker Compose stack checks are from the immediately preceding Compose verification session; the stack was stopped afterward.
- DVC DAG: **not verified**; command failed because Windows denied access to the configured DVC cache path. Dataset fetch/reproduction was not attempted.
- Evaluation: **not rerun**; stored outputs and evaluator code were inspected only.
- GitHub Actions / GHCR latest run: **not verified** after the latest commit.

## Problems and limitations

1. **Registry ownership is ambiguous.** Unifying `src/mlops` and `src/models` without a migration plan risks changing model names, versions, aliases, or the manifest consumed by FastAPI.
2. **Champion criteria are inconsistent across utilities.** Select and document one rule before orchestration or presentation. A defensible current rule is perceptual improvement (LPIPS/FID) subject to a declared PSNR floor/drop guard; SSIM remains a reported fidelity metric.
3. **Training/evaluation are not reproducible in this local checkout.** HR dataset paths are absent and DVC cache access failed. Do not promise a live DVC reproduction until storage/cache access is fixed.
4. **Observability is application-only.** The API endpoint emits metrics, but no Prometheus scraper, Grafana dashboard, alerting, or container resource exporter exists.
5. **Prefect would be a new layer.** It should call existing DVC/scripts and keep training disabled by default; avoid duplicating degradation, evaluation, or registry logic.
6. **The current CI publishing job publishes on pushes to all configured branches, including the feature branch and `main`, after CI succeeds.** It does not deploy to a server. Repository package-write settings and actual Actions execution remain external verification items.
7. **Presentation metadata is missing.** Names, institution, and supervisor are needed for the title slide; no personal details should be invented.

## Exact implementation proposal (for approval)

### Recommended order

1. **Resolve MLOps ownership and Champion policy** before code changes to registry behavior. Keep existing runs and versions immutable.
2. **Add the audit and architecture/workflow documentation**, reflecting the selected registry path and the current limits.
3. **Add Prefect as an optional orchestration layer** calling DVC and existing scripts; validate-only/evaluate-only modes first; training and registry promotion opt-in and disabled by default.
4. **Add metrics infrastructure optionally** (Prometheus scrape config and Grafana provisioned dashboard), reusing `/metrics`; add container metrics only if defense requirements need them.
5. **Strengthen CI** with YAML/Compose validation, coverage, summaries, and security scans while preserving existing checks and appropriately limiting image publication.
6. **Prepare the defense deck and script** from verified results and actual screenshots; require user-provided team/institution/supervisor names.
7. **Verify incrementally** without running training, downloading DVC data, changing checkpoints, overwriting MLflow history, or deleting Docker volumes.

### Candidate files

**Create:**

- `docs/FINAL_PROJECT_AUDIT.md` (this audit)
- `docs/PROJECT_ARCHITECTURE.md`
- `docs/MLOPS_WORKFLOW.md`
- `docs/PREFECT_GUIDE.md`
- `docs/MONITORING_GUIDE.md`
- `docs/MLFLOW_MODEL_REGISTRY.md`
- `docs/DVC_GUIDE.md`
- `docs/DOCKER_GUIDE.md`
- `docs/CI_CD_GUIDE.md`
- `docs/FINAL_DEMO_GUIDE.md`
- `src/orchestration/prefect_flow.py` (optional Prefect entry point; only after approval)
- `requirements-orchestration.txt` or an optional dependency group (keep Prefect out of API runtime dependencies)
- Optional Prometheus/Grafana config and dashboard files, if approved
- `presentation/SRGAN_MLOPS_Defense.pptx`
- `presentation/ORAL_DEFENSE_SCRIPT.md`

**Potential modifications (only after registry/policy approval):**

- `docker-compose.yml` for optional `orchestration` and monitoring profiles; preserve existing services and named volumes.
- `.github/workflows/ci-tests.yml` for validation, coverage, scans, summaries, and safer publishing conditions.
- `pyproject.toml` or an orchestration-specific requirements file for optional Prefect dependencies.
- A selected registry module only if the two existing implementations are formally reconciled.

**Preserve unchanged:** pretrained checkpoints, datasets/DVC versions, existing MLflow database/runs/artifacts, Person 1 source, training scripts, and existing result files.

## Approval boundary

This report completes the audit phase. No Prefect, Prometheus, Grafana, deck, workflow, registry, training, dataset, or checkpoint changes are made in this phase. The next implementation phase requires agreement on the single authoritative registry/Champion policy and the missing presentation identity details.

## Implementation addendum — 2026-12-15

The approved implementation work has since been carried out on `feat/person2-mlops-workflow`. The original audit findings above are retained as historical findings. Current implementation and verification status is recorded in the repository README and linked guides. In particular:

- Registry operations use `SR_SuperResolution_Generator` and guarded, explicit Production promotion; the startup backfill path registers to Staging.
- Prefect is optional and defaults to validation/evaluation. The current trainer is not safely isolated from existing checkpoints, so this branch does not provide or execute a training job.
- Prometheus/Grafana are optional Compose services. Alert rules cover API scrape failure, degraded API readiness, and sustained p95 latency above the existing 2,000 ms SLA. Alert delivery still needs an Alertmanager receiver.
- CI/CT, Docker runtime, and local DVC availability must be described according to actual validation results; configuration alone is not execution evidence.
- No model training, DVC reproduction, dataset download, metric recomputation, MLflow data migration, or Production promotion was performed as part of this implementation.
