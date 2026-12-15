# Controlled continuous-training request process

## What is configured

`.github/workflows/ct-request.yml` is a request-validation workflow, not a training
workflow. A change to the DVC pointer `data/raw.dvc` triggers read-only validation.
An operator can also start it manually for a DVC data update or a reviewed input
drift signal. The API's input-drift observations are not ground-truth accuracy and
do not automatically start training.

The validator checks the existing SRGAN configuration, the DVC pointer, local
train/validation data directories, existing initialization checkpoints, and a new
candidate output path outside `checkpoints/`. It does not download data, run DVC,
write artifacts, call MLflow, or train.

## Approval boundary and current limitation

If a manual request asks for training, the workflow reaches the GitHub Environment
`ct-training-approval`. Repository administrators must configure required reviewers
for that Environment; merely naming an Environment does not create reviewer rules.
After approval the workflow records that the request was reviewed, but it still does
not run training. The existing SRGAN trainer hardcodes best/last checkpoint writes
under `checkpoints/`, so an isolated candidate-training command is not yet safe.

To complete CT execution later, add and test an isolated trainer output path, then
add a separate protected job that requires the configured Environment approval,
validates the candidate, runs the existing LPIPS/FID/PSNR promotion gate, and requires
a second explicit Production approval. That job must not change existing artifacts
or pointers by default. No such training job is configured or executed now.

The production gate requires an incumbent, finite PSNR/LPIPS/FID values, improved
LPIPS and FID, and no more than a 1.5 dB PSNR loss. Passing this gate alone does not
promote a model.
