# Report section - SRGAN for x4 restoration of degraded photographs (Person 2)

## 1. Objective and role in the project
The project restores old, degraded photographs by x4 super-resolution on DIV2K. Person 1 built the SRResNet baseline (pixel-loss training). My contribution is a **generative model, SRGAN**, built on the same generator,
and its comparison with the baseline using both pixel-level metrics (PSNR, SSIM) and perceptual metrics (LPIPS, FID), together with the experiment tracking and evaluation protocol around it.

## 2. Method
The generator is the baseline SRResNet (16 residual blocks, PixelShuffle upsampling, about 1.55 M parameters), initialised from the trained baseline. A VGG-style discriminator (about 5.2 M parameters) is trained against it.
The generator minimises `0.006 * VGG-feature MSE + 0.001 * adversarial BCE + 0.1 * L1`; the discriminator minimises the standard real/fake BCE. Adam is used with lr 1e-4 (G) and 5e-5 (D), divided by 10 after epoch 10.
Training: 20 epochs, batch 8, 350 steps per epoch (56,000 patches), on a Colab Tesla T4 in 1.93 h. The checkpoint with the lowest validation LPIPS (epoch 18) is kept.

## 3. Experimental protocol
Data: DIV2K, degradation blur 2.0 + bicubic x4 + noise 15 + JPEG 30; 700 training, 100 validation, 100 test images (disjoint). Evaluation: the test split, 100 images x 4 crops = 400 patches (LR 64x64 -> HR 256x256),
identical for bicubic, SRResNet and SRGAN; PSNR/SSIM per image, LPIPS (AlexNet), FID (Inception, 2048 features). Model selection used only the validation split.

## 4. Iteration: a failed first run and its diagnosis
A first run with the default weights (content 1.0 on unscaled VGG-feature MSE, pixel 0.01) gave PSNR 17.85 dB, SSIM 0.342, LPIPS 0.627, FID 252.9: worse than the baseline on every metric. The training log showed the content term
carrying 96-99 % of the generator loss and the adversarial term under 4 %, so the generator largely ignored the discriminator, which won completely (D(fake) about 0.0001), while validation SSIM fell steadily.
The second run rescaled the content weight to the paper's value, strengthened the pixel anchor, halved the discriminator learning rate, added a learning-rate decay and used a larger batch.
Run 2 kept the discriminator balanced throughout (D(real) 0.57-0.70, D(fake) 0.35-0.40). The changes were applied together, so this is not an ablation.

## 5. Results (test set)
| Model | PSNR (dB) | SSIM | LPIPS | FID |
|---|---:|---:|---:|---:|
| Bicubic | 22.71 | 0.5378 | 0.7697 | 236.63 |
| SRResNet | 23.62 | 0.5917 | 0.5829 | 220.49 |
| SRGAN | 22.97 | 0.5396 | 0.4332 | 194.17 |

Compared with SRResNet, SRGAN loses 0.65 dB PSNR and 0.052 SSIM but reduces LPIPS by 25.7 % and FID by 11.9 %. SRGAN is not better on every metric.

## 6. Discussion
The baseline minimises a pixel-wise error and therefore produces the most faithful, but smoother, reconstruction, which PSNR and SSIM reward. The SRGAN adds feature-space and adversarial terms that favour realistic texture;
its extra detail is plausible but not pixel-exact, so PSNR/SSIM drop while LPIPS and FID, which measure perceptual similarity and distribution realism, improve. The two families of metrics describe different qualities
(fidelity to the ground truth versus naturalness), and a model can rarely maximise both. Visual inspection agrees: SRGAN textures are sharper than SRResNet's, with occasional colour speckle and border artifacts.

## 7. Limitations
Single training run and seed, without confidence intervals; FID computed on only 400 patches and not comparable with published values; a short 10-epoch baseline that is itself the SRGAN's starting point; synthetic degradation only;
LPIPS/FID used as perceptual proxies without a human study; the generator's BatchNorm layers remain in training mode during the GAN phase; the validation set (100 centre patches) gives a noisy checkpoint-selection signal;
the run-1 to run-2 improvement is not decomposed into individual factors; the checkpoint was selected on LPIPS alone, with no PSNR constraint.

## 8. Future work
Freeze the generator's BatchNorm statistics or use a BatchNorm-free generator (RRDB, as in ESRGAN); a relativistic discriminator; a PSNR-constrained checkpoint selection and the pretrained baseline as an explicit epoch-0 candidate;
network interpolation between the SRResNet and SRGAN weights to trade PSNR against LPIPS in a controlled way; several seeds with bootstrap confidence intervals and a larger FID sample; a longer baseline and GAN phase;
real-world degradations and a small user study; and the planned colourisation extension.
