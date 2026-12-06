# Checkpoints Inventory

All three preserved PyTorch checkpoints have been verified by loading metadata on CPU (no inference or retraining performed):

| File | Role | Epoch | Selection / Validation Metric | Tensors |
|---|---|---:|---|---:|
| `srgan_generator_best.pt` | **Production SRGAN Generator (Run 2)** | 18 | Lowest `val_lpips` = `0.4512` (`val_psnr` = `20.3751 dB`, `val_ssim` = `0.5027`) | 225 (`model_state_dict` & `generator_state_dict`) |
| `srgan_last.pt` | Full Run 2 resumable training state | 20 | Tracks `best_value` = `0.4512` | G: 225, D: 48, plus Adam & StepLR states |
| `srresnet_best.pt` | Person 1 SRResNet baseline (Staging) | 10 | Best `val_psnr` = `21.4824 dB` (`val_ssim` = `0.5662`), MD5 `5662911869e63dfa6351234ac761bcbd` | 225 (`model_state_dict`) |
