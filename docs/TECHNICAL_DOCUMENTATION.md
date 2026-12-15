# Technical Documentation — Person 2 SRGAN & MLOps

## 1. System Overview

This project implements ×4 single-image super-resolution (`64×64` LR → `256×256` HR) on the **DIV2K** dataset under realistic multi-degradation (`Gaussian blur σ = 2.0`, `bicubic ×4 downsampling`, `Gaussian noise std = 15`, `JPEG quality = 30`). Building upon **Person 1's** data pipeline (`third_party_person1/`) and `SRResNet` baseline, **Person 2** delivers:
1. Adversarial **SRGAN** training (`src/models/train_srgan.py`, `src/models/discriminator.py`).
2. Unified **PSNR / SSIM / LPIPS / FID** evaluation (`src/models/evaluate_srgan.py`).
3. **Standardized MLflow Tracking & Model Registry** (`src/models/mlflow_registry.py`, `log_baseline_to_mlflow.py`, `log_srgan_to_mlflow.py`).
4. **Operational Monitoring** for inference latency and input data drift (`src/monitoring/latency.py`, `src/monitoring/data_drift.py`).
5. **Production Model Resolver** for Person 3's API (`src/models/production_model.py`, `backend/app/model_provider.py`).

---

## 2. Model Architectures

### 2.1 Generator (`SRResNet`, reused from Person 1)
Defined in `third_party_person1/src/models/srresnet.py`:
- **Head:** `Conv2d(3 -> 64, kernel=9, padding=4)` + `PReLU`
- **Residual Body:** `16` `ResidualBlock` modules (`Conv 3×3 -> BN -> PReLU -> Conv 3×3 -> BN` with local skip connection)
- **Global Skip:** `Conv2d(64 -> 64, kernel=3, padding=1)` + `BN` added to head features
- **Upsampling (×4):** `2` sequential `UpsampleBlock` modules (`Conv2d(64 -> 256, k=3) -> PixelShuffle(2) -> PReLU`)
- **Tail:** `Conv2d(64 -> 3, kernel=9, padding=4)`
- **Checkpoint compatibility:** `srgan_generator_best.pt` stores the generator weights under both `model_state_dict` and `generator_state_dict` (225 tensors), enabling seamless loading by `predict.py`, `evaluate.py`, ONNX export, and the API provider.

### 2.2 Discriminator (`Discriminator`, Person 2)
Defined in `src/models/discriminator.py` (Ledig et al., 2017):
- **Feature Extractor:** Initial `Conv2d(3 -> 64, k=3, s=1) -> LeakyReLU(0.2)` (no BatchNorm), followed by **7** `DiscriminatorBlock` layers (`Conv 3×3 -> BN -> LeakyReLU(0.2)`) progressively doubling channels (`64 -> 128 -> 256 -> 512`) with strided downsampling (`stride=2` at stages 1, 3, 5, 7).
- **Classifier:** `AdaptiveAvgPool2d(1) -> Flatten -> Linear(512 -> 1024) -> LeakyReLU(0.2) -> Linear(1024 -> 1)`.
- **Output:** Single unbounded logit per image (global discriminator, not PatchGAN), trained with `BCEWithLogitsLoss`.

---

## 3. Loss Functions & Training Methodology

### 3.1 Composite Generator Loss
In `src/models/train_srgan.py` (Run 2 configuration `configs/srgan_config.yaml`):
$$\mathcal{L}_G = \lambda_{\text{pixel}} \mathcal{L}_{L1} + \lambda_{\text{content}} \mathcal{L}_{\text{VGG5,4}} + \lambda_{\text{adv}} \mathcal{L}_{\text{BCE}}$$
with verified Run 2 weights:
- **Pixel L1 stabilization (`pixel_loss_weight = 0.1`):** Prevents color drift and stabilizes adversarial training.
- **VGG19 Perceptual Loss (`content_loss_weight = 0.006`):** MSE in ImageNet-normalized `VGG19.features[:36]` (`conv5_4` post-ReLU), with VGG19 permanently frozen in `.eval()` mode and `torch.no_grad()` on HR targets.
- **Adversarial Loss (`adversarial_loss_weight = 0.001`):** `BCEWithLogitsLoss(D(G(LR)), 1)`.

### 3.2 Run 2 Experimental Configuration (`srgan_x4_run2`)
- **Initialization:** Loaded strictly from Person 1's `checkpoints/srresnet_best.pt` (epoch 10, `val_psnr=21.4824 dB`, MD5 `5662911869e63dfa6351234ac761bcbd`); therefore `needs_warmup = False` (no L1 warmup epochs needed).
- **Dataset Splits:** `700` train images (`repeat=4` → `2800` patches/epoch, `350` batches/epoch at `batch_size=8` with `drop_last=True`), `100` validation images (`val.txt`), `100` test images (`test.txt`, held out strictly for final evaluation).
- **Patch Sizes:** LR `64×64` → HR `256×256`.
- **Optimizers & Schedulers:** Adam (`betas=(0.9, 0.999)`), `generator_lr = 1e-4`, `discriminator_lr = 5e-5` (halved relative to G to prevent D overpowering G), `StepLR(step_size=10, gamma=0.1)` decaying LRs at epoch 10 to `1e-5` (G) and `5e-6` (D).
- **Model Selection Criterion:** `select_metric: val_lpips` (AlexNet LPIPS on validation split). Lowest `val_lpips = 0.4512` occurred at **Epoch 18** (`srgan_generator_best.pt`).
- **Compute & Duration:** Google Colab Tesla T4 (`torch 2.14.1+cu130`), `20` epochs completed in `6938.32 s` (`~115.6 min`, mean `346.9 s/epoch`).

---

## 4. MLOps Architecture (Completed by Person 2)

### 4.1 Standardized MLflow Schema & Model Registry (`src/models/mlflow_registry.py`)
- **Standardized Tags:** `schema_version`, `project`, `task`, `dataset`, `model_type`, `person`, `session_name`, `stage_intent`, `git_commit`.
- **Standardized Parameters:** `model_name`, `learning_rate`, `batch_size`, `epochs`, `scale`, `num_blocks`, `num_features`, `seed`, `patch_size_lr`, `patch_size_hr`.
- **Standardized Metrics:** `test_psnr`, `test_ssim`, `test_lpips`, `test_fid` (plus epoch-level training/validation series in `SRGAN_SuperResolution`).
- **Model Registry (`SR_SuperResolution_Generator`):**
  - `Version 1` (`SRResNet`, `srresnet_best.pt`, epoch 10) → **`Staging`** (alias `staging`).
  - `Version 2` (`SRGAN`, `srgan_generator_best.pt`, Run 2 epoch 18) → **`Production`** (alias `production`).

### 4.2 Monitoring (`src/monitoring/`)
- **Inference Latency (`latency.py`):** `InferenceMonitor` context manager logs per-request `latency_ms`, `throughput_mpix_per_s`, input/output dimensions, device, model version/stage, and `sla_breach` to JSONL and summarizes `mean`, `p50`, `p95`, `min`, `max`.
- **Data Drift (`data_drift.py`):** `build_reference_profile()` computes baseline RGB channel mean/std, 16-bin ITU-R BT.601 luminance histogram, and finite-difference sharpness energy. `check_drift()` and `check_batch_drift()` compute **Population Stability Index (PSI)**, channel mean/std shifts, and sharpness shift against configurable thresholds (`OK` / `WARNING` / `DRIFT`).

### 4.3 Production Model Provider for API (`src/models/production_model.py`, `backend/app/model_provider.py`)
Resolution hierarchy:
1. Explicit `SRGAN_PRODUCTION_CHECKPOINT` environment variable override.
2. MLflow Model Registry `Production` stage / `production` alias lookup (`checkpoint_path` tag).
3. Verified manifest fallback (`configs/production_model.json` → `checkpoints/srgan_generator_best.pt`), enforced with **SHA-256 checksum verification** (`134dd682b1350755f5e5f130800f7b6d1e27b00cb989f5aa2891af3db7cdf307`).
