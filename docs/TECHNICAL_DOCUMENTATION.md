# Technical documentation - SRGAN x4 (Person 2)

> **Provenance note.** The code described here is read from the reference copies in `src/` and from the checkpoints/configs of run 2.
> The run recorded Git commit `d192e134…` (see `logs/run_info.json`). The copies in `src/` have **not yet been verified byte-for-byte
> against that commit**: run `python scripts/verify_sources.py --repo <your clone>` (see `docs/AUDIT_REPORT.md`). Everything about
> hyperparameters below is taken from `configs/srgan_run2.yaml`, which is also embedded in `checkpoints/srgan_generator_best.pt`.

## 1. Task and data
- **Task:** x4 single-image super-resolution of synthetically degraded DIV2K photos (restoration of old photographs).
- **Degradation** (embedded config of the baseline checkpoint): Gaussian blur 2.0, bicubic x4 downsampling, Gaussian noise 15, JPEG quality 30,
  with a per-image seed (CRC32 of the file name) so that every LR image is reproducible.
- **Splits** (from the dataset code and the notebook): 700 training images and 100 test images, disjoint, both taken from `DIV2K_train_HR`;
  100 validation images from `DIV2K_valid_HR`. Lists are in `splits/*.txt` of the team repository.
- **Patches:** LR 64x64 -> HR 256x256. Training uses random crops; validation and test use deterministic crops.

## 2. Generator (shared with the baseline)
The SRGAN generator is **the same `SRResNet` class as Person 1's baseline** (`third_party_person1/src/models/srresnet.py`), about 1.55 M parameters:
9x9 conv + PReLU -> 16 residual blocks (conv3x3-BN-PReLU-conv3x3-BN + skip) -> conv3x3-BN with a global skip connection ->
two x2 upsampling blocks (conv 64->256, PixelShuffle(2), PReLU) -> 9x9 conv to RGB. There is no output activation: the output is unbounded and is clamped
to [0, 1] only for metrics and display. Because the architecture is identical, the SRGAN checkpoint loads with the baseline code.
**The generator is initialised from the trained baseline** (`pretrained_generator: checkpoints/srresnet_best.pt`).

## 3. Discriminator (`src/models/discriminator.py`)
A global VGG-style classifier, about 5.2 M parameters (about 3.4x the generator): conv3x3(64)+LeakyReLU(0.2), then seven Conv-BN-LeakyReLU(0.2) blocks
(channels 64, 128, 128, 256, 256, 512, 512; strides 2,1,2,1,2,1,2), global average pooling, Linear(512,1024), LeakyReLU, Linear(1024,1).
It outputs one **logit** per image (no sigmoid; `BCEWithLogitsLoss` is used). It is a global discriminator, **not** a PatchGAN.

## 4. Losses (`src/models/train_srgan.py`)
Generator loss: `L_G = 0.006 * L_content + 0.001 * L_adv + 0.1 * L_pixel`

| Term | Definition in the code | Weight |
|---|---|---|
| Content (perceptual) | MSE between VGG19 feature maps of SR and HR (`features[:36]`, i.e. up to conv5_4 + ReLU), ImageNet-normalised, VGG frozen and always in eval mode | 0.006 |
| Adversarial | `BCEWithLogits(D(SR), 1)` (non-saturating generator loss) | 0.001 |
| Pixel | L1 between SR and HR | 0.1 |

Discriminator loss: `L_D = 0.5 * [ BCE(D(HR), 1) + BCE(D(SR.detach()), 0) ]`.
The content weight 0.006 is the SRGAN paper's scaling (features rescaled by 1/12.75, i.e. MSE x ~0.006). The pixel term is an addition that anchors
the output to the ground truth. See section 7 for why these weights were chosen.

## 5. Training methodology (run 2, `configs/srgan_run2.yaml`)
| Setting | Value |
|---|---|
| Optimiser | Adam (beta 0.9 / 0.999) for G and D |
| Learning rate | G 1e-4, D 5e-5; StepLR(step 10, gamma 0.1) on both: x0.1 after epoch 10 |
| Batch size / epochs / repeat | 8 / 20 / 4 (350 steps per epoch, 7,000 steps, 56,000 training patches in total) |
| Warm-up epochs | 5, used only when no baseline checkpoint is found (not used in this run) |
| Seed | 42 |
| Checkpoint selection | lowest validation LPIPS (`select_metric: val_lpips`) -> epoch 18 |
| Hardware / time | Tesla T4, Colab; 6,938 s (1.93 h), about 346 s per epoch |
| Mixed precision | not used (FP32) |

Per training step the generator runs once; the discriminator is updated on `SR.detach()`, then the generator is updated on the same SR batch.
The generator's BatchNorm layers stay in training mode during the GAN phase (see limitations).

## 6. Evaluation methodology (`src/models/evaluate_srgan.py`)
Bicubic, SRResNet and SRGAN are evaluated by the same code on the same patches of the **test split**: 100 images x 4 crops = 400 patches
(crop 0 is the centre crop, the others are deterministic random crops seeded by the file name).
- **PSNR / SSIM:** per image on outputs clamped to [0, 1] (SSIM: 11x11 Gaussian window, sigma 1.5), then averaged.
- **LPIPS:** AlexNet backbone, inputs in [0, 1] (`normalize=True`); lower is better.
- **FID:** `torchmetrics` Inception-v3, 2048 features, computed over the 400 patches; lower is better.
- Validation during training is a different protocol (validation images, one centre patch each, batch-averaged PSNR/SSIM): **validation and test numbers are not comparable**
  (for example the best checkpoint has validation PSNR 20.38 dB and test PSNR 22.97 dB).

## 7. Run history: why run 2 exists
Run 1 used content 1.0 (unscaled MSE on VGG features), pixel 0.01, adversarial 0.001, lr 1e-4 for both networks, batch 4, 10 epochs, no scheduler.
Its history (`results/metrics/archive_run1_training_history.csv`) showed the content term at 96-99 % of the generator loss and the adversarial term below 4 %;
the discriminator won completely (D(fake) fell to about 0.0001) and the validation SSIM fell from 0.39 to 0.25. Test result of run 1: PSNR 17.85, SSIM 0.3420, LPIPS 0.6265, FID 252.88.
Run 2 changed the loss weights, the discriminator learning rate, the scheduler, the batch size and the epoch layout together, so it is **not a single-factor ablation**:
we know the rebalanced configuration works, not which individual change mattered most. See `results/figures/run1_vs_run2.png`.

## 8. Reproducibility
Seeds are fixed (42) but GPU training is not bit-exact reproducible. The checkpoints, the exact YAML and the environment (`logs/`) are provided so that the
**evaluation** can be reproduced (see `README.md`). Training can be repeated with the notebook in `notebooks/`.
