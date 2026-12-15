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

## Prefect server, deployment, worker, and schedule

The optional `orchestration` Compose profile includes the Prefect server, an
idempotent deployment bootstrap, and a process worker. The bootstrap creates the
`srgan-local-process` pool if needed, then applies the checked-in `prefect.yaml`
deployments. Project files are mounted read-only in the deployment and worker
containers. Start the services with:

```powershell
docker compose --profile orchestration up -d prefect-server prefect-deploy prefect-worker
docker compose --profile orchestration ps
```

The server persists metadata in the separate `prefect_data` named volume. The
weekly validation schedule remains paused in `prefect.yaml`; deployment does not
activate it. The worker runs flow code from the mounted project. The Prefect base
image supports read-only validation; evaluation also requires the project ML
dependencies and local data/checkpoints to be available to the worker. Evaluation
continues to write only to a temporary directory.

## Training boundary

`--mode train` requires both `--training-opt-in` and a recorded
`--approval-reference`, then still stops. The existing SRGAN trainer hardcodes its
best and last checkpoint paths under `checkpoints/`, so it cannot currently be
orchestrated safely without risking the protected checkpoints. No training command
exists in this flow until a separately reviewed output-isolation design is approved.

## Deployments, schedule, and new-data requests

`prefect.yaml` declares the weekly validation deployment with its schedule initially
paused, plus a separate manual `new-data-request-review` deployment. The latter
checks that `data/raw.dvc` exists and reports whether local inputs satisfy existing
pipeline prerequisites. It never runs `dvc pull`, `dvc repro`, evaluation, or
training. Inspect both deployments in the Prefect UI at `http://localhost:4200`.
Activate the weekly schedule only after the team approves periodic validation and
confirms the worker has the intended DVC state. The new-data deployment remains
manually triggered and does not ingest data.

The validation task retries transient task failures twice with a 15 second delay.
Evaluation has no automatic retry to avoid unexpectedly repeating an expensive
evaluation. Prefect records flow/task states and logs when connected to the server.
Deployment and worker configuration can be statically tested; runtime startup and
schedule registration still require a host with Docker daemon access. The schedule
remains paused until a human explicitly activates it.
