# Results Analysis — SRGAN (Run 2) vs SRResNet Baseline

## 1. Quantitative Test Set Comparison (Unified Protocol)

Evaluated once after model selection on the held-out `test` split (`100` DIV2K images × `4` deterministic crops = `400` patches; `LPIPS` with AlexNet; `FID` with Inception-v3 `2048`-d features):

| Model | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| **Bicubic** | 22.7118 | 0.5378 | 0.7697 | 236.63 |
| **SRResNet (Baseline)** | **23.6237** | **0.5917** | 0.5829 | 220.49 |
| **SRGAN (Run 2, Ep 18)** | 22.9733 | 0.5396 | **0.4332** | **194.17** |
| **SRGAN − SRResNet** | −0.6504 | −0.0521 | **−0.1497** | **−26.32** |

*(Note: Person 1's earlier `test_metrics_person1_legacy.json` reported `PSNR 20.6858 dB` / `SSIM 0.5626` using batch-averaged single central crops without LPIPS/FID. Re-evaluating SRResNet inside `evaluate_srgan.py` ensures a strictly apples-to-apples comparison on identical patches.)*

---

## 2. Training & Validation Dynamics (Run 2, Epochs 1–20)

From `results/metrics/training_history.csv` and `results/metrics/validation_metrics.csv`:
- **Discriminator Equilibrium:** Across all 20 epochs, `d_prob_real` remained in `[0.5737, 0.7030]` (around `0.63` in epochs 16–20) and `d_prob_fake` in `[0.3490, 0.3953]` (around `0.38` in epochs 16–20), demonstrating healthy adversarial equilibrium without mode collapse or discriminator saturation.
- **StepLR Decay Effect (Epoch 10 → 11):** Lowering `generator_lr` (`1e-4 -> 1e-5`) and `discriminator_lr` (`5e-5 -> 5e-6`) stabilized validation LPIPS from an oscillating `0.4564–0.5965` range (epochs 1–10) into a tighter `0.4512–0.4742` band (epochs 11–20).
- **Best Checkpoint Selection (Epoch 18):** Validation LPIPS reached its global minimum of **`0.4512`** (`0.45118959`) at epoch 18 (`val_psnr = 20.3751 dB`, `val_ssim = 0.5027`). By contrast, epoch 1 had the highest `val_psnr` (`20.8797 dB`) but the second-worst `val_lpips` (`0.5925`), confirming why selecting on `val_lpips` is essential for SRGAN.

---

## 3. Interpretation: The Perception–Distortion Trade-off

SRGAN **improves perceptual quality substantially** over SRResNet (`LPIPS: 0.5829 -> 0.4332`, **−25.7%**; `FID: 220.49 -> 194.17`, **−11.9%**) while trailing SRResNet on pixel-wise fidelity (`PSNR: −0.65 dB`, `SSIM: −0.0521`), and still outperforming Bicubic on all four metrics.

This matches the well-known **perception–distortion trade-off** (Blau & Michaeli, 2018; Ledig et al., 2017):
- `SRResNet` optimizes pixel-wise `L1`, converging toward the conditional expectation of plausible high-resolution details, which suppresses high-frequency edges and textures (smooth/blurry appearance, high PSNR/SSIM, poor LPIPS/FID).
- `SRGAN` optimizes perceptual VGG19 features plus adversarial realism, synthesizing sharp stone, foliage, and fabric micro-textures visible in `results/images/test_examples/example_00.png`–`example_05.png`. Even when synthesized fine textures are slightly shifted at the pixel level (penalizing PSNR/SSIM), they align closely with human visual perception and deep feature distributions (improving LPIPS and FID).

---

## 4. Run 1 vs Run 2 Comparison

| Aspect | Run 1 (`params_repo_snapshot.yaml`) | Run 2 (`srgan_config.yaml`, `v4_run2.ipynb`) |
|---|---|---|
| Batch size / Repeat | `4` / `8` | `8` / `4` |
| Epochs | `50` | `20` |
| Generator / Discriminator LR | `1e-4` / `1e-4` | `1e-4` / `5e-5` (slower D prevents dominance) |
| Loss weights (VGG / Adv / L1) | `1.0` / `0.001` / `0.01 (default)` | `0.006` / `0.001` / `0.1` (rebalanced) |
| StepLR (`step_size` / `gamma`) | `25` / `0.5` | `10` / `0.1` |
| Saved results status | Missing (`sessions/srgan_x4_run1` empty) | Complete (20 epochs, ep 18 best, test evaluated) |

---

## 5. Limitations & Future Improvements

1. **Moderate Training Budget (20 Epochs):** Training stopped at 20 epochs (~1h56m on T4 GPU); longer training with cosine annealing or ESRGAN/RRDB blocks could further lower FID and reduce subtle checkerboard/ringing artifacts visible in flat regions.
2. **Small Test Sample Size for FID (`n = 400` patches from 100 images):** While 4 crops/image stabilized FID compared to 100 single patches, FID remains more reliable at larger sample counts (`n >= 2000`).
3. **Relativistic / Wasserstein Adversarial Losses (RaGAN) & Removal of BatchNorm:** Upgrading `SRResNet` + `Discriminator` to ESRGAN-style RRDB without BatchNorm is a natural next architectural step.
4. **Live GPU Profiling:** `InferenceMonitor` latency logs should be benchmarked on the target deployment GPU/ONNX runtime before tightening production SLA thresholds.
