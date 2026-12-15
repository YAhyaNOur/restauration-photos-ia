# Optional Prefect orchestration

Prefect is an optional coordinator around the existing pipeline. DVC remains the
pipeline definition and the Python evaluator remains the evaluation implementation.
The Prefect flow validates the DVC `evaluate_srgan` stage and can call the existing
`src/models/evaluate_srgan.py` script. It does not call `dvc repro`, fetch data,
train a model, register a version, or promote a model.

## Install and validate

Install Prefect separately from API/runtime dependencies:

```powershell
python -m pip install -r requirements-orchestration.txt
python -m src.orchestration.prefect_flow --mode validate
```

Validation is the default. It reports missing local data/checkpoint/config
prerequisites without starting evaluation. In the audited checkout, DIV2K HR data
and processed training data are absent, so evaluation is expected to report blocked.

To explicitly evaluate with the existing script:

```powershell
python -m src.orchestration.prefect_flow --mode evaluate
```

Evaluation requires the existing data and checkpoints. Its outputs are written to a
temporary directory and returned to the flow caller; existing project metric reports
are not overwritten. No metric values are synthesized by the flow.

## Prefect server profile

Start the optional server from Docker Compose:

```powershell
docker compose --profile orchestration up -d prefect-server
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
python -m src.orchestration.prefect_flow --mode validate
```

The server persists its own metadata in the separate `prefect_data` named volume.
The Python flow executes locally in the caller's Python environment; this avoids a
container without the project evaluation dependencies or the host's DVC data.

## Training boundary

`--mode train` requires both `--training-opt-in` and a recorded
`--approval-reference`, then still stops. The existing SRGAN trainer hardcodes its
best and last checkpoint paths under `checkpoints/`, so it cannot currently be
orchestrated safely without risking the protected checkpoints. No training command
exists in this flow until a separately reviewed output-isolation design is approved.

## Deployments, schedule, and new-data requests

`prefect.yaml` declares a weekly validation deployment with its schedule initially paused, plus a separate manual `new-data-request-review` deployment. The latter checks that `data/raw.dvc` exists and reports whether local inputs satisfy the existing pipeline prerequisites. It never runs `dvc pull`, `dvc repro`, evaluation, or training. Enable the weekly schedule only after the team has configured and verified a local process work pool and worker on a machine with the repository and intended DVC state.

With the Prefect server running and `PREFECT_API_URL` set, create the process pool and start its worker from the repository root:

```powershell
prefect work-pool create --type process srgan-local-process
prefect worker start --pool srgan-local-process
```

Then apply the checked-in definitions with `prefect deploy --all` and inspect them in the Prefect UI. Do not enable the scheduled deployment until the team approves periodic validation. The new-data deployment remains manually triggered and does not ingest data.

The validation task retries transient task failures twice with a 15 second delay. Evaluation has no automatic retry to avoid unexpectedly repeating an expensive evaluation. Prefect records flow/task states and logs when connected to the server. Deployment and schedule creation have not been runtime-verified in this environment because Prefect is not installed and Docker is unavailable.
