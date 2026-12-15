# Project Audit Report — Person 2 SRGAN

**Audit Date:** 2026-12-06  
**Target Reference Commit:** `d192e134ba0f13564ee14529d65a847f41c51a34` (`https://github.com/YAhyaNOur/restauration-photos-ia`)  
**Constraint Compliance:** Zero retraining, zero CPU-intensive neural-network inference, zero fabricated metrics or images.

---

## 1. Source Code Verification vs GitHub Commit `d192e134ba0f13564ee14529d65a847f41c51a34`

| File | Result | Size (bytes) | SHA-256 | Notes |
|---|---|---:|---|---|
| `src/models/train_srgan.py` | **MATCH** | 21,753 | `a3c185361e51baa028296d354a9f182b07e6d002ac390e6ec78e8d09ae5b4d3a` | Byte-for-byte identical to commit `d192e134` (and `src.zip` in repo) |
| `src/models/evaluate_srgan.py` | **MATCH** | 13,434 | `e89684774790ee888ef45d515c8f268a90c58b0d3d26dfea99c2d03ef94e81fc` | Byte-for-byte identical to commit `d192e134` (and `src.zip` in repo) |
| `src/models/discriminator.py` | **MATCH** | 2,366 | `be5257de58d01b6b03b0d3bc8038a4dffb137e918947aaec2bfd96d743e8324a` | Byte-for-byte identical to commit `d192e134` (and `src.zip` in repo) |

### Additional Upstream & Extension Findings
- **Upstream `src.zip` vs `HEAD` (`d192e134`):** `log_srgan_to_mlflow.py` differed by 75 bytes (`2502` B in `src.zip` vs `2577` B in `d192e134`).
- **Person 2 MLOps Completion Additions:** Added `src/models/mlflow_registry.py`, `src/models/production_model.py`, `src/monitoring/latency.py`, `src/monitoring/data_drift.py`, `backend/app/model_provider.py`, updated `log_baseline_to_mlflow.py` and `log_srgan_to_mlflow.py` for standardized logging + `Staging`/`Production` registry management, and isolated all Person 1 code inside `third_party_person1/`.

---

## 2. Notebook Audit

| Notebook | Role | Audit Verdict |
|---|---|---|
| `notebooks/Person2_SRGAN_Training_Colab_noDVC_v4_run2.ipynb` | **Canonical Run 2 Colab training & export notebook** | Contains exact Run 2 config (`batch_size=8`, `epochs=20`, `disc_lr=5e-5`, `content_loss_weight=0.006`, `pixel_loss_weight=0.1`, `step_size=10`, `gamma=0.1`, `PROTECTED_SESSIONS=("srgan_x4_run1",)`). |
| `notebooks/Person2_SRGAN_Training_Colab_noDVC_v3_BACKUP_before_run2.ipynb` | Pre-Run-2 backup | Preserved unchanged; lacks Run 2 loss rebalancing & session isolation guards. |
| `notebooks/srgan_x4_run2.ipynb` | Partial CPU copy based on v3 | Preserved unchanged; only cells 2, 4, 6 executed (`torch 2.14.1+cpu`, no GPU), uses v3 `make_config` rather than v4 Run 2 weights. |
| `notebooks/00_Results_and_Monitoring_Explorer.ipynb` | **New local results explorer** | Executed cleanly locally without GPU; reads Run 2 CSVs, JSONs, visualizations, MLflow registry, and monitoring outputs. |

---

## 3. Checkpoint & Integrity Verification

All 64 preserved files (checkpoints, notebooks, configs, results) passed SHA-256 verification via `scripts/verify_integrity.py` (`logs/sha256_manifest.json`):
- `checkpoints/srresnet_best.pt`: epoch `10`, `val_psnr=21.4824`, `val_ssim=0.5662`, `225` tensors, MD5 `5662911869e63dfa6351234ac761bcbd` (matches `environment.txt`).
- `checkpoints/srgan_generator_best.pt`: epoch `18`, `val_lpips=0.4512`, `val_psnr=20.3751`, `val_ssim=0.5027`, `225` tensors (`model_state_dict` & `generator_state_dict`), SHA-256 `134dd682b1350755f5e5f130800f7b6d1e27b00cb989f5aa2891af3db7cdf307`.
- `checkpoints/srgan_last.pt`: epoch `20`, generator (`225` tensors), discriminator (`48` tensors), Adam optimizers, and StepLR schedulers.

---

## 4. Metrics & Registry Verification

- `final_test_metrics.csv`, `srgan_test_metrics.json`, `srresnet_test_metrics_full.json`, `comparison_report.json`, and `configs/production_model.json` match to `< 1e-9` precision:
  - SRGAN Test: `PSNR = 22.9733 dB`, `SSIM = 0.5396`, `LPIPS = 0.4332`, `FID = 194.17`.
- MLflow Model Registry populated via `scripts/register_existing_run_to_mlflow.py` (`logs/mlflow_registry_export.json`):
  - `SR_SuperResolution_Generator` `v1` (`SRResNet`) → `Staging`
  - `SR_SuperResolution_Generator` `v2` (`SRGAN` Run 2 epoch 18) → `Production`
- Unit tests (`python -m pytest -v tests`): **4 / 4 passed** (`test_mlflow_registry.py`, `test_monitoring.py`, `test_production_model.py`).
