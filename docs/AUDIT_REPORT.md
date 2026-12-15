# Final audit report - Person 2 (SRGAN)

Audited input: `Person2_SRGAN.zip` (64 files, 213 MB). Nothing in it was modified; the originals are copied byte-for-byte (SHA-256 verified) into this folder.

## 1. What was found
| Item | Finding |
|---|---|
| Results | `final_test_metrics.csv`, `comparison_report.json`, `README_results.txt` and the two JSON files agree and match the figures reported by the author exactly. |
| Final notebook | `notebooks/Person2_SRGAN_Training_Colab_noDVC_v4_run2.ipynb`: its `make_config` equals the YAML saved with the results (batch 8, 20 epochs, repeat 4, content 0.006, pixel 0.1, D lr 5e-5, scheduler 10/0.1). |
| Misleading notebook | `notebooks/archive/srgan_x4_run2.ipynb` has session name `srgan_x4_run2` but still contains the run-1 hyperparameters (batch 4, 10 epochs, content 1.0, pixel 0.01, D lr 1e-4, no scheduler) and none of the run-2 safeguards. Do not use it to reproduce run 2. Its only saved output is a "NO GPU DETECTED" stop. It has one feature v4 lacks: the hard GPU stop. |
| Best generator | `checkpoints/srgan_generator_best.pt`: epoch 18, validation LPIPS 0.4512, generator only, keys `model_state_dict` + `generator_state_dict`, embedded config. |
| Last checkpoint | `checkpoints/srgan_last.pt`: epoch 20, generator + discriminator + optimisers + schedulers (81 MB). |
| Baseline | `checkpoints/person1_baseline/srresnet_best.pt`: epoch 10, validation PSNR 21.48 / SSIM 0.566; its md5 equals the one recorded in the run (`logs/environment.txt`), so it is exactly the baseline used. Embedded training config: batch 4, 10 epochs, lr 1e-4, repeat 8, `num_workers: 2`. |
| Training history | `training_history.csv` = run 2 (20 epochs, consistent with `validation_metrics.csv`). The separate `training_history.csv` supplied earlier is run 1 (failed) and is archived as `results/metrics/archive_run1_training_history.csv`. |
| Duplicates / strays | FID Inception weights file named `... (1).pth` (valid: its SHA-256 matches the official file tag; 95.6 MB; auto-downloaded by torch-fidelity; **not shipped**). `src/data/raw.dvc` and `.gitignore` belong to Person 1's DVC tracking and are not part of Person 2 (not shipped; still in the original zip). |
| Cosmetic issues in generated reports | `comparison_report.json` points to a stale folder (`metrics/examples/`; examples are in `results/images/test_examples/`) and labels bicubic "Bicubique". Left untouched. |
| Training health | D(real) 0.57-0.70, D(fake) 0.35-0.40 over all epochs; generator-loss shares content 21-23 %, adversarial 12-14 %, pixel 63-66 %; 6,938 s on a Tesla T4. |

## 2. What was missing and what was done
| Missing in the upload | Action |
|---|---|
| Source code (`train_srgan.py`, `evaluate_srgan.py`, `discriminator.py`) | Added **reference copies** in `src/models/` (see section 3: not yet verified against the training commit). |
| MLflow import script | Added `src/utils/log_results_mlflow.py` (tested on synthetic results with MLflow 3.18). |
| Person 1 dependencies | Read-only copies in `third_party_person1/` (`srresnet.py`, `dataset.py`, `metrics.py`), kept separate from Person 2 code. |
| `configs/` | `configs/srgan_run2.yaml` (exact config of the run) and `params_repo_snapshot.yaml` (repo `params.yaml` at run time: its `srgan:` block is **stale**, with old values; never train or evaluate with it). |
| `requirements.txt` | Created from the versions recorded in `logs/environment.txt`. |
| Documentation | `README.md`, `docs/TECHNICAL_DOCUMENTATION.md`, `docs/RESULTS_ANALYSIS.md`, `docs/REPORT_SECTION.md`, this report and the checklist. |
| Figures | Added `metrics_comparison.png`, `training_summary.png`, `run1_vs_run2.png`, `qualitative_test_examples.png`, all generated from the actual metrics, histories and images (no values typed by hand). |
| Verification tools | `scripts/verify_sources.py` (tested on a temporary Git repo) and `scripts/make_qualitative_figure.py` (assembly tested; model inference part not run). |

## 3. Source provenance (open item)
The training commit is `d192e134ba0f13564ee14529d65a847f41c51a34`. The files in `src/` are reference versions that were not checked byte-for-byte against it.
Check with `python scripts/verify_sources.py --repo <your clone>`; it prints MATCH / DIFFERENT per file (line endings are normalised). If a file differs, replace the copy with
`git show d192e134…:<path>` and tell me, because the documentation was written from the copies.

## 4. Still missing / not done
1. **Source verification** against the commit (above).
2. **Sessions ZIP, per-epoch generator snapshots (`epoch_generators/`), MLflow database/`mlruns`:** not in the upload, so `logs/` holds only run info, environment and `README_results.txt`. The per-epoch history is complete in the CSV files.
3. **Executed-notebook outputs / Colab console log:** no saved notebook contains the outputs of the real run.
4. **5-panel figure LR | Bicubic | SRResNet | SRGAN | GT:** needs inference with PyTorch, which was not available during this audit. Run `scripts/make_qualitative_figure.py` locally (it also checks that its SRGAN output reproduces the saved SRGAN images). Meanwhile `qualitative_test_examples.png` (Bicubic | SRResNet | SRGAN | HR, real images) is provided.
5. **Evaluation reproduction on the author's PC** is not demonstrated: the test data and PyTorch were not available during the audit. The command is in `README.md`.
6. **Baseline provenance** to confirm (most probably trained in Colab with Person 1's script and parameters).
7. **MLflow registry (Staging/Production), monitoring (latency, drift) and the API hook** from the team task list are **not part of this folder**: they were not built on the final code and are not claimed here.
8. Statistical limits (single seed, 400-patch FID) cannot be fixed without new experiments.

## 5. What was not touched
No training was restarted. No checkpoint, notebook, metric file or image from the upload was changed or deleted. Person 1's SRResNet files are included only as read-only references.
