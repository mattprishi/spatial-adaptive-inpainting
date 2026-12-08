# I²SB/LBM: completed ready-model and short-adaptation comparison

The completed scope is I²SB and LBM, with four historical baselines rerun.
FLUX and spatial ablations are deferred; no full 20,000-update jobs are scheduled.
See [results](results/comparison-20261207/REPORT.md) and
[protocol metadata](results/protocol-current.json).

## Fixed evaluation protocol

The 108 historical source IDs and their order are preserved: OTR hard 24,
OTR easy 24, CLWD 24, ABO-RU 24, and PITA 12 (unpaired). Quality aggregates use
96 paired examples. PITA contributes timing and qualitative outputs only.
All current methods use the identical reconstructed input/target/mask files.

- Long side 512, batch 1, fixed inference seed 42 for every image, one first-image warmup.
- Shared resize/padding and compositing onto the original pixel grid; metrics at original resolution.
- Timer includes PIL preparation, inference, inverse resize and compositing, with CUDA synchronization.
  Loading weights, file IO, metric computation and output writing are excluded.
- Masked PSNR derives from mean per-image masked MSE; global LPIPS AlexNet/SSIM,
  masked MAE, outside-mask preservation, per-image timings and p50/p95 are recorded.
- Model precision is explicit: I²SB FP32, LBM BF16 autocast, diffusion baselines FP16,
  LaMa FP32. Each method retains its precision before and after adaptation.
- Latency runs are serial, after both training jobs exit. These are single timing
  passes, not repeated estimates of timing variability across runs.

CLWD/OTR input PSNR/MAE/SSIM exactly match the historical pilot. ABO-RU has small
reconstruction differences: delta masked PSNR 4.318e-6 dB, MAE 4.113e-5,
SSIM -1.055e-5. Historical PNG hashes are unavailable, so byte identity to that
pilot is not claimed. Baselines are rerun to avoid mixing old and new copies.
The original DejaVu Sans font hash and Pillow 11.3.0 synthesis recipe are pinned.
Source counts, reconstructed file hashes and input-metric verification are in
`results/comparison-20261207/provenance/`.

## Initialization and adaptation

- I²SB: official `inpaint-freeform1020` EMA checkpoint; original OT-ODE, beta_max=1,
  clip_denoise=false, Gaussian masked endpoint and known-pixel enforcement.
  Pretrained at 256, evaluated and adapted at 512: an explicit resolution transfer.
- LBM: official `jasperai/LBM_relighting` checkpoint. Its initial result is transfer
  from relighting, not a released watermark-removal/inpainting checkpoint.
- Baseline weights, steps, prompt, guidance and strengths follow `results/baselines.json`.
  Weight revisions/checksums are pinned in the downloaded provenance metadata.

Both models update the complete denoiser for 1000 optimizer updates at effective
batch 8, LR 1e-5, seed 42, size 512: 8000 sample presentations with identical
per-update sample indices. Microbatch is 2 for LBM, 1 for I²SB. I²SB uses EMA .99;
LBM uses its latent plus pixel/perceptual objective with pixel_weight=10.
Different model objectives, parameter counts and initial pretraining remain;
equal sample exposure is not equal compute or an architecture-isolated comparison.

Training has 21,391 CLWD/OTR examples; validation has 1,119. Decoded clean-image
SHA256 groups isolate train/validation/test. Validation runs every 250 updates
on 64 fixed examples balanced across CLWD/OTR, using four sampling steps.
Both selected checkpoints are update 1000. Test scores are never used to select
checkpoints. Validation-based selection during training uses the padded training
grid; reported curves use the shared original-grid evaluation protocol.

Both methods have before/after curves at NFE 1, 2, 4, 8, 16, 32. Ready-model test
curves were evaluated before training; ready-model validation curves were computed
after training from the unchanged official checkpoints. Paired bootstrap intervals
resample clean-image clusters (2000 repetitions) and do not capture training-seed
variability. The validation PSNR/latency frontier covers the two adapted methods;
it does not include baseline validation curves. No unique winner is selected.

## Execution

The reference server used Linux, Python 3.12, two A100-SXM4-80GB GPUs, and
PyTorch 2.8.0+cu126. `scripts/bootstrap.sh` installs research dependencies and pinned
upstream code; the portable fresh-install path has syntax checks but was not
reinstalled end to end. The observed environment reused an existing CUDA stack.
Dataset archives and model weights are excluded from Git.

Preparation utilities (run from repository root in the project environment):

1. `scripts/fetch_assets.py` downloads SDXL initialization/VAE, ADM and CLWD assets;
   `data/prepare_training.py` builds paired train/validation data.
2. `scripts/restore_pilot.py` reconstructs the fixed test. It additionally requires
   the historical DejaVu Sans font at `.cache/pilot-font/DejaVuSans.ttf` and Pillow
   11.3.0 installed into `.cache/pilot-prep-pillow`. The font SHA is checked against
   `results/baselines.json`. These prerequisites are not downloaded by bootstrap.
3. `scripts/fetch_ready_sota.py` and `scripts/convert_ready_sota.py` download and wrap
   the official initializations; `scripts/prepare_baselines.py` pins baseline assets.
   BrushNet additionally uses the pinned fork and isolated dependencies described
   in README's baseline setup.
4. `scripts/compare_ready.py` measures the ready models and baselines.
5. `scripts/run_short_bridges.py` launches LBM/I²SB training on separate GPUs,
   resumes saved runs if present, evaluates all curves serially, then writes a report.
   It requires 100 GiB free disk space at startup for atomic training checkpoints.

The FLUX adapter/trainer and `scripts/run_comparison_v3.py` are retained as deferred
work, not as measured results. Full FLUX training has not been validated; its small
Diffusers/PEFT adapter test passes. Use `run_short_bridges.py` for the completed scope.

## Rebuild the saved report without GPUs or model weights

Install NumPy and Matplotlib, then run:

```bash
python scripts/summarize_comparison_v3.py --models lbm i2sb \
  --runs-root results/comparison-20261207/evaluations \
  --training-root results/comparison-20261207/training \
  --output /tmp/spatial-comparison-report
```

The snapshot contains 53 completed evaluations (29 test and 24 validation), all
per-image metrics and run configurations, training/validation logs and provenance.
Absolute project prefixes in copied metadata are replaced by relative paths.
Recorded manifest/code hashes describe the original server files; absolute-path
manifests will hash differently in another checkout. The original measurements
are preserved in the saved numerical values.

Validation: six SOTA tests and one small Flux LoRA test pass. All 53 evaluations
were checked for matching IDs/order and target hashes within each split, fixed
512/seed42/one-warmup protocol, expected counts and zero changes outside masks.
Code hashes of training modules match those recorded by the training jobs.
The older screening runs do not enter this comparison.
