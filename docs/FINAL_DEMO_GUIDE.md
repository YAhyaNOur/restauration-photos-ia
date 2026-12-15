# Final academic demo guide (10 minutes)

Use only the existing checkpoints, stored evaluation artifacts, and running
services. Do not train, download DIV2K, run DVC reproduction, or recalculate the
reported evaluation during the demo. Replace identity placeholders with details
provided by the team; do not infer student, institution, or supervisor names.

## 10-minute sequence

| Time | Action | Evidence to show |
|---|---|---|
| 0:00–1:00 | Explain photo restoration and x4 task | Existing project scope |
| 1:00–2:00 | Show DVC graph/config and explain data lineage | `dvc.yaml`, `data/raw.dvc`; state whether local data is available |
| 2:00–3:00 | Show stored metric report and explain trade-off | Stored PSNR/SSIM/LPIPS/FID with sample-count caveat |
| 3:00–4:00 | Show MLflow experiments and canonical model name | `SR_SuperResolution_Generator`; read-only status first |
| 4:00–5:00 | Show promotion guard and no-auto-promotion behavior | missing/invalid metrics and approval required |
| 5:00–6:00 | Show Prefect UI and safe validation deployment | schedule is configured but paused; no DVC pull or training |
| 6:00–7:30 | Submit one sample image through Swagger `/docs` or UI | input image and x4 output; do not expose user data |
| 7:30–8:30 | Show Prometheus, Grafana, and prediction drift summary | operational metrics; output baseline may report unavailable |
| 8:30–9:15 | Show CI/CD and CT request workflow | main-only GHCR publishing; CT request stops before training |
| 9:15–10:00 | State limitations, deployment and rollback procedure | DVC access, optional Prefect runtime, Docker host, deployment target |

## Preconditions and fallbacks

- Start default Compose services and optional monitoring only when Docker access is
  available and existing volumes are preserved.
- If Docker is unavailable, show static Compose configuration and prior recorded
  runtime evidence; label it as prior evidence.
- If DIV2K data is absent, show DVC pointers and explain that evaluation is blocked.
- Do not create or claim new metric results for the presentation.
- Prefect deployment screens require the optional server, local worker, deployment,
  and configured pool. If unavailable, show the source/config and report the
  limitation. Input and prediction drift are distribution checks, not accuracy.

## Suggested 16-slide outline

1. Project title — `[Student names]`, `[institution]`, `[supervisor]` placeholders.
2. Context and photo-restoration problem.
3. Objectives and x4 super-resolution scope.
4. DIV2K dataset and DVC lineage; disclose local data availability.
5. Existing SRResNet baseline (Person 1).
6. Existing SRGAN candidate (Person 2).
7. Evaluation protocol and PSNR/SSIM/LPIPS/FID definitions.
8. Stored results and perceptual/fidelity trade-off; cite stored report only.
9. DVC pipeline stages and remote/cache limitation.
10. MLflow Tracking experiments and artifact lineage.
11. Canonical Model Registry and Champion/Production guard.
12. Docker Compose services and persistent MLflow volume.
13. FastAPI and React inference path.
14. Prefect safe validation/evaluation orchestration; training disabled.
15. CI/CD, CT request boundary, Prometheus/Grafana monitoring and limitations.
16. Live demo, limitations, next steps, and conclusion.

## Speaker-note rules

For every result slide, distinguish stored historical experimental results from newly
implemented MLOps configuration. Do not claim the current checkout reproduced the
DIV2K pipeline or ran the latest CI/Docker services unless those checks are run and
recorded immediately before the presentation.
