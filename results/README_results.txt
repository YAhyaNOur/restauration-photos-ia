Person 2 - SRGAN x4 (DIV2K) - results exported from Google Colab
Session: srgan_x4_run2 | mode: full | device: cuda (Tesla T4) | epochs: 20
Repo commit: d192e134ba0f13564ee14529d65a847f41c51a34
Best epoch (lowest validation LPIPS): 18  (val PSNR 20.38 dB, SSIM 0.5027, LPIPS 0.4512)

Folders:
  checkpoints/  srgan_generator_best.pt (generator only, loadable by predict.py/evaluate.py), srgan_last.pt (full state)
  metrics/      training_history.csv, validation_metrics.csv, final_test_metrics.csv + JSON reports from evaluate_srgan.py
  plots/        generator loss, discriminator loss, PSNR/SSIM, LPIPS, discriminator balance
  images/       lr/, srgan/, hr/, comparisons/, full_images/, training_samples/, test_examples/
  config/       srgan_config.yaml (exact config used), params_repo_snapshot.yaml, run_info.json, environment.txt, pip_freeze.txt

Protocol: the best model was chosen on the VALIDATION split (val_lpips). The TEST split was used once, for the final
evaluation only. Test-set PSNR/SSIM are averaged per image, LPIPS (AlexNet), FID (Inception, 4 crops per image).

Final test metrics (metrics/final_test_metrics.csv):
model,psnr,ssim,lpips,fid,split,n_patches,crops_per_image,fid_features
Bicubic,22.711824826032547,0.5378167775459588,0.7697164249420166,236.6326446533203,test,400,4,2048
SRResNet,23.623703750842132,0.5916718024946749,0.5828675210475922,220.4905548095703,test,400,4,2048
SRGAN,22.97329880242239,0.5395975785702467,0.43316837787628176,194.16952514648438,test,400,4,2048

