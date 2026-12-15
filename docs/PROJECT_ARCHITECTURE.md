# SRGAN photo restoration architecture

## Existing application and model components

```mermaid
flowchart LR
  UI[React and Nginx] -->|/api| API[FastAPI]
  API --> REG[MLflow Model Registry]
  API --> CKPT[Verified local checkpoint fallback]
  ML[Existing evaluator scripts] --> DATA[DVC versioned DIV2K data]
  ML --> REG
  DVC[DVC pipeline definition] --> DATA
  API -->|/metrics| PROM[Prometheus optional]
  PROM --> GRAF[Grafana optional]
  PREF[Prefect optional flow] --> DVC
  PREF --> ML
  MLFLOW[MLflow Tracking and Registry] --- REG
```

Person 1's SRResNet is the baseline and Person 2's SRGAN is the candidate. Their
training and evaluation implementations remain separate and unchanged. The shared
evaluation code reports PSNR, SSIM, LPIPS, and FID; no new metric is derived by
monitoring.

## Online services

The default Compose stack is MLflow, FastAPI, and React/Nginx. FastAPI loads the
current `SR_SuperResolution_Generator` Production version when the registry is
available and checks the local manifest/checkpoint fallback. The existing
`/health` and `/metrics` endpoints are the operational interface. Compose profiles
add optional Prefect server or Prometheus/Grafana without replacing the existing
services or `mlflow_data` volume.

## Offline pipeline and orchestration

DVC remains the source of truth for split, degradation, SRResNet, and SRGAN stages.
Prefect optionally validates the configured SRGAN DVC evaluation stage and invokes
the existing SRGAN evaluator. It never runs `dvc repro`, downloads data, or trains.
Evaluation output is isolated in a temporary directory to preserve exported reports.
The CT request workflow validates a proposed request only; it does not execute
training.

## Model lifecycle

`SR_SuperResolution_Generator` is the official MLflow model name. The existing
LPIPS/FID/PSNR promotion gate is shared by the lifecycle tools. A candidate requires
an incumbent and finite metric values. A passing gate is not approval: commands must
also receive explicit Production approval. The default registry CLI action is
read-only status. Existing MLflow data and the Production manifest are not migrated
or overwritten automatically.

## Observability boundaries

Prometheus scrapes only existing FastAPI operational metrics. Grafana shows
readiness, request volume/status, inference errors, and the latency summary emitted
by FastAPI. Input drift is evaluated against an LR input reference profile; SR
prediction feature summaries are logged separately and scored only when a distinct
approved SR-output reference profile is supplied. Neither distribution drift nor
API health measures output quality without paired ground-truth labels.
