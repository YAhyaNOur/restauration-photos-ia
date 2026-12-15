# MLflow Model Registry policy

## Canonical model identity

`SR_SuperResolution_Generator` is the canonical registered model name. The FastAPI
provider, `configs/production_model.json`, and the shared registry helpers must use
this identity. `src/models/mlflow_registry.py` remains the API-facing registry
client. `src/mlops/registry.py` reuses its model-name constant and owns the existing
LPIPS/FID/PSNR promotion gate.

The older `SuperResolution_X4` identity may exist in a local or remote MLflow store.
This change does not rename, delete, migrate, or rewrite any experiments, runs,
artifacts, model versions, aliases, or stages under either identity. Inspect and
plan any data migration separately before attempting one.

## Champion and Production

The existing Production model is the incumbent Champion. A candidate can pass the
existing policy only when all of these values are present and finite for both the
candidate and incumbent:

- LPIPS must improve (lower is better).
- FID must improve (lower is better).
- PSNR must not fall by more than the existing default guard of 1.5 dB.

The guard is intentionally conservative when there is no Production incumbent:
promotion is denied. Missing, invalid, or non-finite policy values also deny
promotion. SSIM remains a reported evaluation metric; it is not part of the current
promotion gate. This policy does not create or infer new metric values.

Passing the metric gate is only a recommendation. It does not itself update the
MLflow `production` alias/stage or `configs/production_model.json`. The registry
command defaults to read-only `status`. Registry setup/evaluation requires the
explicit `--action setup-and-promote` option, and changing Production additionally
requires `--approve-production`. Even with that flag, a failed gate leaves
Production unchanged.

The setup command may log runs and create Staging versions when explicitly run;
those MLflow writes are separate from training. It reads existing checkpoints and
exported metrics. The lower-level `register_and_transition_model` helper also
enforces the same gate and explicit approval for a Production transition. Use it
for Staging registration by default. Do not invoke setup against a shared tracking
store merely to query status; use the default status action for read-only inspection.

## Operational checks

Read-only status:

```powershell
python -m src.mlops.registry --action status
```

Evaluate and register staging candidates without authorizing a Production change:

```powershell
python -m src.mlops.registry --action setup-and-promote
```

Explicitly authorize the Production update if the existing gate passes:

```powershell
python -m src.mlops.registry --action setup-and-promote --approve-production
```

The last command can modify MLflow aliases/stages and the local Production pointer.
Use it only with the intended tracking URI and after reviewing the gate report.
Never use this workflow to retrain or overwrite a checkpoint.
