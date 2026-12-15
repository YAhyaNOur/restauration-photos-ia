# Docker Compose services

The default `docker-compose.yml` services are:

| Service | Local URL | Purpose |
|---|---|---|
| MLflow | `http://localhost:5000` | Tracking and Model Registry |
| FastAPI | `http://localhost:8000` | Inference and health/metrics API |
| Frontend | `http://localhost:3000` | React UI through Nginx |

Start the default stack with `docker compose up --build`. The MLflow store uses the
existing named volume `mlflow_data`; do not remove it for normal shutdown. Stop
containers with `docker compose down` (without `-v`).

## Optional profiles

```powershell
docker compose --profile orchestration up -d prefect-server
docker compose --profile monitoring up -d prometheus grafana
```

Prefect UI/API is at `http://localhost:4200`; Prometheus is at
`http://localhost:9090`; Grafana is at `http://localhost:3001`. The Prefect server
profile persists its own metadata in `prefect_data`. The flow itself runs in the
host Python environment so it can use the local DVC checkout and evaluation
dependencies.

Prometheus and Grafana persist separately in `prometheus_data` and `grafana_data`.
The default three services do not require these profiles.

## Windows OneDrive build context

The frontend directory in this workspace contains OneDrive reparse-point behavior
that previously caused Docker to reject the build context. The frontend image was
successfully built from a temporary clean context outside OneDrive. On this machine,
use that clean context or an ordinary Git checkout outside OneDrive. Do not alter
frontend source or `.dockerignore` to work around the host filesystem behavior.

Compose YAML validation does not require Docker daemon access. Starting containers,
pulling optional images, and checking service health do. In this session Docker CLI
was present, but access to the Docker Desktop named pipe was denied; runtime checks
are therefore not verified.

## Dedicated images

The backend Compose service now uses `Dockerfile.inference` and the existing MLflow service keeps the original `Dockerfile`. `Dockerfile.training` is built by CI and is available behind the optional `training` Compose profile. Its default command is `--help`; the Compose data/checkpoint/log mounts are read-only, so it is not a runnable training deployment. This is deliberate: `train_srgan.py` currently writes checkpoints into the protected `checkpoints/` directory and does not support isolated candidate outputs. Do not override the safe command or start training until that output-isolation gap is fixed and approved.

The inference image uses the API-only requirements file. The API currently writes JSONL logs into its project log directory and consumes mounted checkpoint/log paths; non-root execution was not enabled because permissions on the existing bind mounts are environment dependent. Image builds are configured in GitHub Actions, but were not executed locally because Docker daemon access is denied.
