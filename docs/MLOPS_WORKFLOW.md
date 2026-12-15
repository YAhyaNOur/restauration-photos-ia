# MLOps workflow

## Safe default path

1. Keep data versions and pipeline stages in DVC.
2. Run validation with `python -m src.orchestration.prefect_flow --mode validate`.
3. If required local inputs are present, explicitly request evaluation with
   `--mode evaluate`; the existing SRGAN evaluation script writes to a temporary
   output folder through the Prefect task.
4. Review metrics produced by an authorized evaluation. This implementation does
   not recompute the stored project results during setup.
5. Register candidates in Staging. Production promotion requires the existing gate
   and an explicit approval flag.
6. Serve through the existing FastAPI model provider and observe API metrics through
   the optional Prometheus/Grafana profile.

## Safety defaults

- Registry CLI default: read-only `status`.
- Prefect CLI default: validation only.
- Prefect training mode: rejected because the existing trainer writes to protected
  checkpoint paths.
- CT request: validation only, then human review; no training job runs.
- Monitoring: operations only; no model-quality metrics are inferred.
- GHCR publication: only a successful CI/build on a push to `main`.

## Current reproducibility limits

The audited checkout lacks local DIV2K HR directories and the DVC cache could not be
accessed. DVC pull/reproduction and evaluation were not run. Stored results are
historical artifacts and are not represented as new evaluation in this workflow.
