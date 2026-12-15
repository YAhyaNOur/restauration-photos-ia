# DVC data and pipeline guide

`data/raw.dvc` tracks the raw data location; `dvc.yaml` defines seven existing
stages: `split`, `degrade_train`, `degrade_valid`, `train`, `evaluate`,
`train_srgan`, and `evaluate_srgan`. Their dependencies, `params.yaml` sections,
outputs, and evaluation metrics are declared in the stage definitions. A tracked
`dvc.lock` is present, but its recorded `train` and `train_srgan` parameters differ
from the current `params.yaml`. For example, locked SRResNet uses batch size 4 and
10 epochs while current params specify 8 and 20; the locked SRGAN settings also
differ from the current config. Treat the lock/output state as stale until a
maintainer reconciles it with the intended artifacts. Do not use `dvc repro` as a
verification shortcut: it can run training and overwrite checkpoints. The Google
Drive remote is named in `.dvc/config`; local OAuth secrets belong only in ignored
`.dvc/config.local` and must never appear in Git or logs.

The current environment has no local `data/raw/DIV2K_train_HR` or
`data/raw/DIV2K_valid_HR`. `dvc dag` was attempted and failed before graph output
because Windows denied access to the configured shared DVC cache path. No pull,
remote credential check, or reproduction was attempted.
Accordingly, full data reproducibility is not verified.

When a maintainer intentionally restores credentials and data access, inspect the
remote and cache first. `dvc pull` downloads tracked data; `dvc repro` may execute
training stages and overwrite checkpoints. Do not run those commands in routine
validation or on a shared worktree without reviewing stage status and outputs.

The Prefect validation task reads `dvc.yaml` and reports missing resources. It does
not invoke DVC commands. The CT request validator checks the DVC pointer and local
dataset directories without fetching data.
