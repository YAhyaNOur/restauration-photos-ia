# CI, image publishing, and deployment

## CI

`.github/workflows/ci-tests.yml` runs Flake8, Black, pytest, workflow YAML parsing,
Docker Compose validation, and image builds on every branch push and pull request.
It validates the existing MLflow image, dedicated inference and training images,
and frontend image. GHCR publishing depends on successful quality and Docker build
jobs and is restricted to push events on `main`. The publishing job uses the
GitHub-provided `GITHUB_TOKEN` with package-write scope; no token value is stored
in the repository.

## Deployment status

The repository has no configured deployment target, cloud account, SSH key, runtime
environment, or deployment credentials. GHCR publication creates images only; it
does not deploy them. A production deployment requires an approved target, package
pull permissions, protected GitHub Environment and reviewer rules, secret storage,
health checks, rollback instructions, and a decision on persistent MLflow storage.

Safe staging/prod procedure once a target is approved:

1. Publish an immutable `main` commit image tag after CI passes.
2. Deploy that exact tag to a staging environment with persistent MLflow storage.
3. Check API health, inference, registry resolution, and monitoring.
4. Obtain a human production approval through a protected Environment.
5. Promote the same immutable image tag and monitor rollback criteria.

No deployment command or cloud infrastructure is configured in this branch.

## Staging, production, and rollback boundary

The repository currently has MLflow `Staging` and `Production` model states, but
does not define separate staging/production API deployments, environment-specific
Compose files, or protected GitHub Environment settings. GHCR publishing is not a
deployment. Do not treat the CT approval Environment as a staging/prod deploy
environment; its required reviewers must be configured in GitHub settings.

For a future rollback, first identify a previously approved MLflow version and its
artifact/checkpoint, then record the current Production version and manifest. A
reviewer must authorize restoration; update the registry pointer and
`configs/production_model.json` together, restart API replicas to clear their
cached model, verify `/health`, `/models/production`, and inference, and retain the
pre-rollback values for another rollback. This is documentation only; there is no
automated rollback command, and this task did not modify the real Production
pointer. The candidate promotion gate is not an incident rollback policy; the team
must approve an explicit rollback override design before automating one.
