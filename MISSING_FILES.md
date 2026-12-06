# Missing Files & Unverified Items Report

This file transparently documents every item that was absent from the provided workspace or could not be executed in the local CPU environment. **No missing data, metrics, or images were fabricated.**

---

## 1. Missing Experimental Artifacts

| Item | Expected / Referenced Location | Status | Impact & Mitigation |
|---|---|---|---|
| **Run 1 Training History & Artifacts** | `sessions/srgan_x4_run1/` (`checkpoints/`, `epoch_generators/`, `mlflow_backup/`, `samples_srgan/`) | **Empty directories in workspace** | Run 1 configuration is preserved via `configs/params_repo_snapshot.yaml` and `notebooks/Person2_SRGAN_Training_Colab_noDVC_v3_BACKUP_before_run2.ipynb`, and compared honestly against Run 2 in `results/visualizations/fig4_run1_vs_run2_configuration_and_status.png`. No Run 1 loss or metric values were fabricated. |
| **External Image Bank (`Banque`)** | `image_bank/` | **Not provided in workspace prior to packaging** | `image_bank/README.md` documents the absence. All 38 existing generated images from Run 2 are preserved unmodified in `results/images/`. |
| **Standalone SRResNet Validation Patches** | Validation comparison `LR \| Bicubic \| SRResNet \| SRGAN \| HR` | **Not exported separately during Colab Run 2** | `results/images/test_examples/example_00.png`–`example_05.png` provide full 4-way test comparisons (`Bicubic \| SRResNet \| SRGAN \| HR`), while `results/images/lr/`, `srgan/`, and `hr/` provide validation `LR \| Bicubic \| SRGAN \| HR` patches (combined in `fig6_qualitative_comparison_panel.png`). |
| **Standalone Test LR Patches (`64x64`)** | Test comparison `LR \| Bicubic \| SRResNet \| SRGAN \| HR` | **Not exported separately by `evaluate_srgan.py`** | `evaluate_srgan.py` saved concatenated 4-panel images (`Bicubique \| SRResNet \| SRGAN \| HR (verite)`) in `results/images/test_examples/`. |
| **DIV2K Raw & Processed Datasets** | `data/raw/DIV2K_*`, `data/processed/*_LR` | **Tracked externally via DVC** (`third_party_person1/raw.dvc`, 3.98 GB / 900 files) | Excluded intentionally from lightweight code/results archive; reproducible via `dvc pull` using Person 1's `third_party_person1/dvc.yaml`. |
| **Third-Party Inception Cache** | `weights/weights-inception-2015-12-05-6726825d (1).pth` (95.6 MB) | **Preserved in original workspace, omitted from final ZIP** | Standard `torch-fidelity` Inception-v3 weight file automatically downloaded on demand; omitted from `Person2_SRGAN_FINAL.zip` to stay GitHub-friendly (<100 MB per file). |

---

## 2. Operations Intentionally Not Executed (CPU Constraint)

- **No SRGAN / SRResNet model training or retraining** was run locally.
- **No full dataset evaluation or GPU/CPU inference** was executed locally (`evaluate_srgan.py` / `predict.py` on DIV2K).
- **CI linters (`flake8`, `black`)** were not installed in the local Python 3.11 environment; code formatting and line limits (≤120 chars per `.flake8` and `pyproject.toml`) were manually maintained and remain verifiable in GitHub Actions (`.github/workflows/ci-tests.yml`).
