# Person 2 — SRGAN ×4 Super-Resolution & MLOps (`restauration-photos-ia`)

Academic and production-ready deliverables for **Person 2 (SRGAN, Perceptual Metrics, MLflow Registry, Monitoring & API Model Resolution)** built on top of Person 1's DIV2K data pipeline and SRResNet baseline.

---

## 1. Project Objectives

1. **Perceptual Super-Resolution (×4):** Extend Person 1's MSE/L1-trained `SRResNet` baseline into an adversarial **SRGAN** (Ledig et al., 2017) combining VGG19 perceptual loss, L1 pixel stabilization, and a global 8-block CNN discriminator.
2. **Unified Perceptual Evaluation:** Benchmark **Bicubic**, **SRResNet**, and **SRGAN** on the exact same 400-patch DIV2K test protocol (100 test images × 4 deterministic crops) using **PSNR**, **SSIM**, **LPIPS** (AlexNet), and **FID** (Inception-v3, 2048 features).
3. **Standardized MLflow Tracking & Model Registry:** Standardize logged tags, parameters, metrics, and artifacts across all runs (`SRResNet_Baseline`, `SRGAN_SuperResolution`, `SR_Comparison`) and manage `SR_SuperResolution_Generator` transitions across `Staging` and `Production`.
4. **Operational Monitoring:** Provide lightweight **inference latency/throughput tracking** (`src/monitoring/latency.py`) and **input LR data drift detection** (`src/monitoring/data_drift.py`).
5. **API Production Model Integration:** Expose a deterministic Production checkpoint resolver (`src/models/production_model.py` and `backend/app/model_provider.py`) for Person 3's FastAPI backend.

---

## 2. Verified Final Test Results (Run 2, DIV2K Test Split — 400 Patches)

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS (AlexNet) ↓ | FID (2048-d) ↓ |
|---|---:|---:|---:|---:|
| **Bicubic** | 22.7118 | 0.5378 | 0.7697 | 236.63 |
| **SRResNet (Baseline, Ep 10)** | **23.6237** | **0.5917** | 0.5829 | 220.49 |
| **SRGAN (Run 2, Ep 18 Best)** | 22.9733 | 0.5396 | **0.4332** | **194.17** |
| **Delta (SRGAN − SRResNet)** | −0.6504 | −0.0521 | **−0.1497 (−25.7%)** | **−26.32 (−11.9%)** |

> **Honest Interpretation (Perception–Distortion Trade-off):** SRGAN does **not** outperform SRResNet on pixel-wise distortion metrics (PSNR/SSIM), because adversarial & perceptual losses reconstruct high-frequency textures rather than pixel-averaged smooth estimates. On perceptual metrics, SRGAN strongly outperforms SRResNet, reducing LPIPS by **25.7%** and FID by **11.9%**.

---

## 3. Repository & Directory Structure

```text
Person2_SRGAN/
├── README.md
├── requirements.txt
├── environment.yml
├── .env.example
├── .gitignore
├── .flake8
├── pyproject.toml
├── MISSING_FILES.md
├── configs/                  # Exact Run 2 configs, pip freeze, env, Production manifest
├── notebooks/                # Colab Run 2 & backup notebooks + local Results Explorer
├── src/
│   ├── models/               # train_srgan.py, evaluate_srgan.py, discriminator.py,
│   │                         # mlflow_registry.py, log_*_to_mlflow.py, production_model.py
│   └── monitoring/           # latency.py, data_drift.py
├── backend/app/              # model_provider.py for Person 3 API integration
├── third_party_person1/      # Unmodified Person 1 files (SRResNet, data pipeline, DVC, splits)
├── checkpoints/              # srgan_generator_best.pt (ep 18), srgan_last.pt (ep 20), srresnet_best.pt (ep 10)
├── results/                  # Preserved metrics, plots, saved images & generated fig1–fig6
├── image_bank/               # Reserved for external Banque images (status documented in README)
├── logs/                     # SHA-256 manifest, commit diff, MLflow export, monitoring & pytest logs
├── docs/                     # Technical docs, results analysis, report section, audit, checklist
├── scripts/                  # Env setup, MLflow backfill, visualization, monitoring & integrity scripts
└── tests/                    # Unit tests for MLflow registry, monitoring, and Production API provider
```

---

## 4. Quickstart: Environment & Reading Results Locally (No Training / No GPU)

### Setup Python Environment
```powershell
# Windows PowerShell
.\scripts\setup_env.ps1
```
Or using Conda:
```bash
conda env create -f environment.yml
conda activate person2-srgan
```

### Explore Notebooks, Results, MLflow & Monitoring
```powershell
# 1. Open the local results & monitoring explorer notebook
jupyter notebook notebooks/00_Results_and_Monitoring_Explorer.ipynb

# 2. Populate local MLflow SQLite database from existing Run 2 & baseline artifacts (no retraining)
python scripts/register_existing_run_to_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3. Verify file SHA-256 integrity, checkpoints, and run unit tests
python scripts/verify_integrity.py
python -m pytest -v tests
```

### API Integration (Person 3 Backend)
```python
from backend.app.model_provider import get_model_provider

provider = get_model_provider()
checkpoint_path = provider.get_checkpoint_path()   # -> checkpoints/srgan_generator_best.pt
health = provider.health_payload()                 # stage="Production", epoch=18, sha256 verified
```

---

## 5. Git Branch Push Guide

To push this organized project to a dedicated Git branch on GitHub:
```bash
git checkout -b feat/person2-srgan-mlops-final
git add .
git status
git commit -m "Complete Person 2 SRGAN: MLflow registry, monitoring, API provider, docs & Run 2 results"
git push -u origin feat/person2-srgan-mlops-final
```
*(Note: `checkpoints/srgan_last.pt` is 81.4 MB, below GitHub's 100 MB file limit; if your team tracks `.pt` weights via DVC/LFS instead of Git, keep `*.pt` in `.gitignore` and push via `dvc push`.)*
