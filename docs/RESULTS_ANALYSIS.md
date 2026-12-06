# Results analysis - Bicubic vs SRResNet vs SRGAN

All numbers below are the actual test results (`results/metrics/final_test_metrics.csv`): test split, 100 images x 4 crops = 400 patches, x4 super-resolution.

| Model | PSNR (dB) up | SSIM up | LPIPS down | FID down |
|---|---:|---:|---:|---:|
| Bicubic | 22.7118 | 0.5378 | 0.7697 | 236.63 |
| SRResNet (baseline) | **23.6237** | **0.5917** | 0.5829 | 220.49 |
| SRGAN (run 2, epoch 18) | 22.9733 | 0.5396 | **0.4332** | **194.17** |

![metrics](../results/figures/metrics_comparison.png)

## Differences
| Comparison | PSNR | SSIM | LPIPS | FID |
|---|---:|---:|---:|---:|
| SRGAN - SRResNet | -0.650 dB | -0.0521 | -0.1497 (-25.7 %) | -26.32 (-11.9 %) |
| SRGAN - Bicubic | +0.261 dB | +0.0018 | -0.3365 (-43.7 %) | -42.46 (-17.9 %) |
| SRResNet - Bicubic | +0.912 dB | +0.0539 | -0.1868 (-24.3 %) | -16.14 (-6.8 %) |

**SRGAN is not better on every metric.** SRResNet wins on PSNR and SSIM; SRGAN wins on LPIPS and FID. SRGAN's SSIM is essentially equal to bicubic's (0.5396 vs 0.5378),
and its PSNR is only 0.26 dB above bicubic.

## Why SRResNet has higher PSNR and SSIM
The baseline is trained to minimise a pixel-wise L1 error (its logged training loss is `train_loss_l1`). When several sharp images are compatible with the same blurry, noisy input,
the pixel-wise optimum is a conservative "average" answer: the output is slightly smooth but close to the ground truth pixel by pixel. PSNR and SSIM measure exactly this pixel-level and local-structure fidelity,
so the baseline scores highest on them. The SRGAN is additionally pushed by a VGG feature loss and an adversarial loss to look like a real sharp photograph. To do so it synthesises high-frequency texture
(edges, grain, fine detail) that is plausible but not aligned with the true pixels. Plausible-but-misplaced detail is penalised by PSNR/SSIM, hence the 0.65 dB and 0.052 SSIM loss.

## Why SRGAN has lower LPIPS and FID
LPIPS compares deep-network features of the two images and FID compares the feature distribution of the generated images with that of real images. Both reward natural-looking textures
and are insensitive to small spatial misplacements, which is precisely what the perceptual and adversarial terms optimise. Smooth outputs (bicubic, and to a lesser extent SRResNet) are statistically unlike real photographs,
which gives them higher LPIPS and FID. Perceptual quality and pixel-level accuracy are different objectives: improving one generally costs some of the other (the "perception-distortion trade-off").
Note that the pixel term (weight 0.1) in the generator loss is what keeps the SRGAN's PSNR within 0.65 dB of the baseline instead of several dB lower (run 1 reached only 17.85 dB).

## Training behaviour supporting the result
- Discriminator output stayed balanced for all 20 epochs (D(real) 0.57-0.70, D(fake) 0.35-0.40), unlike run 1 where D(fake) collapsed to about 0.0001 (`results/figures/run1_vs_run2.png`).
- Weighted generator-loss shares were stable: content 21-23 %, adversarial 12-14 %, pixel 63-66 %.
- Validation LPIPS improved from 0.5925 (epoch 1) to 0.4512 (epoch 18); validation PSNR moved between 17.72 and 20.88 dB with no upward trend, consistent with the perception-distortion trade-off.
  The validation-PSNR dip at epoch 2 (17.72 dB) recovered by epoch 3.
- The checkpoint is epoch 18, but validation LPIPS is within 0.002-0.011 of the best value for every other epoch from 13 to 20, so the choice of epoch 18 over its neighbours is within noise.

## Visual comparison (real images)
`results/figures/qualitative_test_examples.png` stacks the six real test composites (columns: Bicubic | SRResNet | SRGAN | HR ground truth; Bicubic is the upsampled LR input).
`results/images/comparisons/` shows validation patches as LR | SRGAN | HR. In these images SRGAN restores visibly more texture (stone, fur, fine edges) than SRResNet, which is smoother.
It also shows artifacts: speckled colour noise in some textures (for example test example 00) and faint border/grid artifacts on some validation patches (for example val 0801).
A 5-panel LR | Bicubic | SRResNet | SRGAN | GT figure can be generated with `scripts/make_qualitative_figure.py` (needs PyTorch; not yet run, see the checklist).

## Statistical caveats (read before quoting the numbers)
- **Single run, single seed:** no confidence intervals. GAN training is variable; another seed could change the numbers.
- **FID on 400 patches with 2048-dimensional features:** the covariance estimate is rank-deficient, so FID is noisy and **not comparable with published FID values**; only the relative ordering under identical protocol is meaningful, and a 26-point gap is probably, but not provably, larger than the noise.
- **The baseline is short:** SRResNet was trained for 10 epochs (batch 4, repeat 8), reaching validation PSNR 21.48 dB. A longer baseline would raise its PSNR/SSIM and likely narrow the SRGAN's LPIPS/FID advantage; the SRGAN also started from it.
- **Baseline provenance:** `checkpoints/person1_baseline/srresnet_best.pt` has an embedded config with `num_workers: 2`, which matches the Colab baseline-training cell rather than the repository's `num_workers: 0`, so it was most probably trained in Colab with Person 1's script and parameters (not Person 1's own checkpoint). To be confirmed by the author.
- **Test split use:** the test split was evaluated once per run (run 1 and run 2). Run-2 hyperparameters were chosen from run 1's training log and a diagnosis, not by searching on test scores, but run 1's test result was known when run 2 was designed.
- **Synthetic degradation:** results hold for the blur+noise+JPEG degradation used here, not for real scanned photographs. LPIPS/FID are proxies; no human study was done.
