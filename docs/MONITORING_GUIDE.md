# SRGAN monitoring

The FastAPI service already exposes Prometheus text metrics at `/metrics`. The
optional `monitoring` Compose profile adds Prometheus and Grafana and scrapes the
existing backend service at `backend:8000/metrics` every 15 seconds.

```powershell
docker compose --profile monitoring up -d prometheus grafana
```

- Prometheus UI: `http://localhost:9090`
- Grafana: `http://localhost:3001`
- Provisioned dashboard: **SRGAN / SRGAN API monitoring**

The dashboard shows only metrics emitted by the API: readiness, request rate by
route/status, inference errors, API latency p50/p95 summary, and latency observation
count. API latency percentiles are summaries calculated by the existing monitor;
they are not Prometheus histograms. They can therefore be viewed as snapshots, not
aggregated across replicas as histogram quantiles.

This dashboard contains no PSNR, SSIM, LPIPS, FID, or inferred model-quality
metrics. Input drift is exposed through the existing API endpoint and logs; it is
not a ground-truth measure of output quality. Named volumes `prometheus_data` and
`grafana_data` persist service data and are separate from the existing `mlflow_data`
volume. Do not remove volumes during routine verification.

Prometheus loads `monitoring/prometheus/alerts.yml` for API scrape failure, degraded API readiness, and sustained p95 latency above the existing 2,000 ms SLA. These rules are configured, but alert notifications require an Alertmanager receiver, which this repository does not currently provide.

## Input and prediction drift

The API writes privacy-minimized JSONL request events to
`logs/api_requests.jsonl` (method, route template, status, elapsed time), inference
measurements to `logs/inference_latency.jsonl`, and input-drift reports to
`logs/data_drift.jsonl`. It does not log query values or uploaded image bytes.

`POST /monitoring/drift` and the inference response header `X-Drift-Severity`
report **input** image distribution drift against the existing DIV2K LR reference
profile. Successful inference also writes output feature summaries (dimensions,
RGB moments, luminance histogram and a sharpness proxy) to
`logs/prediction_drift.jsonl`; generated image bytes are not persisted by this
monitor. `GET /monitoring/prediction-drift` returns the sample count and latest
report. `X-Prediction-Drift-Severity` is `UNAVAILABLE` until a distinct
`results/metrics/reference_prediction_drift_profile.json` is supplied from
approved SR output samples. Do not reuse the LR input profile for SR outputs.

These are input/output distribution signals, not a measure of restoration quality.
PSNR, SSIM, LPIPS, and FID require paired ground-truth data and are not computed for
user uploads. No EvidentlyAI or Alibi Detect dependency is needed for the existing
lightweight feature and PSI/summary implementation. The prediction profile is not
present in this checkout, so prediction drift scoring is configured but unavailable
until the team creates and reviews a modality-matched baseline.
