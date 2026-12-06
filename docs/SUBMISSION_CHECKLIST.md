# Submission checklist - Person 2 (SRGAN)

Status legend: DONE = verified in this audit, PENDING = needs an action from the author, NOT INCLUDED = out of this folder's scope.

| # | Item | Status |
|---|---|---|
| 1 | Test results table matches the result files (Bicubic / SRResNet / SRGAN) | DONE |
| 2 | Best generator checkpoint identified (epoch 18) and preserved | DONE |
| 3 | Last training checkpoint (epoch 20) preserved | DONE |
| 4 | Exact run-2 configuration saved (`configs/srgan_run2.yaml`) | DONE |
| 5 | Final notebook identified (v4_run2); misleading notebook flagged | DONE |
| 6 | Training history (run 2) and failed run 1 archived | DONE |
| 7 | Training curves and metric figures generated from real data | DONE |
| 8 | Real visual comparisons (Bicubic / SRResNet / SRGAN / HR) | DONE (6 test composites + validation patches) |
| 9 | Documentation: architecture, losses, training, evaluation, results analysis, report section, limitations | DONE |
| 10 | Honest interpretation: SRGAN is not better on every metric | DONE |
| 11 | Source files in `src/` verified against commit `d192e134…` | **PENDING** (`scripts/verify_sources.py`) |
| 12 | 5-panel figure with LR panel and recomputed SRResNet/SRGAN | **PENDING** (`scripts/make_qualitative_figure.py`, needs PyTorch) |
| 13 | Evaluation reproduced locally (README section 4) | **PENDING** |
| 14 | Baseline provenance confirmed (Colab-trained with Person 1's script?) | **PENDING** |
| 15 | MLflow database / Sessions ZIP added to `logs/` | **PENDING** (not in the upload) |
| 16 | Executed notebook / console log of the real run | **PENDING** (not in the upload) |
| 17 | MLflow registry (Staging/Production), monitoring and API hook | **DONE** (`src/mlops/`) |
| 18 | Large files: `srgan_last.pt` is 81 MB; use DVC or Git LFS, do not commit to plain Git | NOTE |

**Readiness:** the scientific content (results, analysis, report text, figures, configuration, checkpoints) and MLOps deliverables (standardized MLflow logging, Staging/Production Model Registry, latency + data-drift monitoring, and API Production model resolver) are complete and verified.
Items 11-16 should be closed before final submission if the instructors require full reproducibility; none of them changes the reported numbers.
