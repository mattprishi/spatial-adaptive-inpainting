# Ready SOTA models before and after short adaptation

Common test: 108 original source IDs; 512 long side; fixed inference seed 42; one first-image warmup. Metrics use 96 paired images; timings include PITA.

| Stage | Model | Steps | Masked PSNR dB | LPIPS | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pretrained | brushnet | 50 | 8.627 | 0.08014 | 2059.498 | 2075.278 |
| pretrained | i2sb | 1 | 20.709 | 0.02664 | 230.857 | 237.604 |
| pretrained | i2sb | 2 | 20.822 | 0.02436 | 456.085 | 462.967 |
| pretrained | i2sb | 4 | 20.366 | 0.02355 | 907.585 | 914.719 |
| pretrained | i2sb | 8 | 19.828 | 0.02367 | 1811.067 | 1818.742 |
| pretrained | i2sb | 16 | 19.434 | 0.02419 | 3614.886 | 3622.962 |
| pretrained | i2sb | 32 | 19.198 | 0.02466 | 7225.527 | 7235.480 |
| pretrained | input | — | 9.372 | 0.07580 | — | — |
| pretrained | lama | — | 19.433 | 0.02852 | 26.636 | 71.553 |
| pretrained | lbm | 1 | 9.776 | 0.07257 | 146.627 | 160.075 |
| pretrained | lbm | 2 | 9.652 | 0.07305 | 219.537 | 230.724 |
| pretrained | lbm | 4 | 9.557 | 0.07360 | 352.847 | 371.469 |
| pretrained | lbm | 8 | 9.666 | 0.07268 | 598.831 | 620.307 |
| pretrained | lbm | 16 | 9.731 | 0.07214 | 1147.684 | 1181.975 |
| pretrained | lbm | 32 | 9.788 | 0.07171 | 2209.564 | 2266.920 |
| pretrained | sdxl-inpaint | 20 | 10.258 | 0.06984 | 1122.607 | 1153.204 |
| pretrained | sdxl-turbo | 4 | 11.056 | 0.06954 | 388.158 | 398.447 |
| finetuned | i2sb | 1 | 22.173 | 0.01880 | 230.474 | 237.232 |
| finetuned | i2sb | 2 | 22.132 | 0.01713 | 456.221 | 463.039 |
| finetuned | i2sb | 4 | 21.576 | 0.01692 | 907.547 | 914.427 |
| finetuned | i2sb | 8 | 20.979 | 0.01720 | 1810.573 | 1817.930 |
| finetuned | i2sb | 16 | 20.571 | 0.01773 | 3617.882 | 3627.355 |
| finetuned | i2sb | 32 | 20.329 | 0.01817 | 7224.628 | 7242.620 |
| finetuned | lbm | 1 | 18.105 | 0.02201 | 147.291 | 163.511 |
| finetuned | lbm | 2 | 16.959 | 0.02656 | 218.471 | 236.703 |
| finetuned | lbm | 4 | 16.256 | 0.02993 | 339.962 | 359.280 |
| finetuned | lbm | 8 | 16.155 | 0.03200 | 601.152 | 628.102 |
| finetuned | lbm | 16 | 16.014 | 0.03350 | 1130.287 | 1159.813 |
| finetuned | lbm | 32 | 15.923 | 0.03445 | 2130.312 | 2191.330 |

![Quality versus latency](quality_latency.svg)

## Changes after adaptation

- lbm, 4 steps: Δ masked PSNR +6.699 dB; paired clean-image bootstrap 95% CI [+5.927, +7.516].
- i2sb, 4 steps: Δ masked PSNR +1.210 dB; paired clean-image bootstrap 95% CI [+0.738, +1.760].

## Training cost

| Model | Adaptation | Trainable parameters | Updates × batch | Update time, min | Last session wall time, min | Selected update | Peak GPU GB |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| lbm | full denoiser | 2426231044 | 1000 × 8 | 52.4 | 59.2 | 1000 | 56.6 |
| i2sb | full denoiser | 552807171 | 1000 × 8 | 67.3 | 72.7 | 1000 | 38.4 |

## Interpretation

A positive paired change means higher masked PSNR after the fixed adaptation budget; it does not prove convergence or a general SOTA ranking.
There is no hard latency limit. The non-dominated validation points in masked PSNR / p50 latency are:
- i2sb, 1 steps: 21.362 dB, 235.6 ms.
- lbm, 1 steps: 18.724 dB, 149.0 ms.

LPIPS can favor a different point. Check per-dataset metrics before selecting the architecture for spatial ablations.

## Artifact notes

Each evaluation contains metrics.json, run.json, per_image.jsonl and a COMPLETE marker. Training folders contain configurations, per-update logs, validation logs and completion records.
Snapshot paths are project-relative; recorded manifest/code SHA256 values describe original server files. No images, datasets, model weights or credentials are included.

## Limitations

- 108-image reconstructed pilot: 96 paired examples, 12 PITA without clean targets
- ABO-RU reconstruction has small differences from historical input metrics; all current methods use the identical new copy
- LBM published initialization is relighting, not a released watermark/inpainting checkpoint
- I2SB ready inpainting checkpoint uses OT-ODE and was pretrained at 256; all current inference/fine-tuning is at 512
- FLUX is deferred and not included in this before/after comparison
- One training seed; bootstrap CIs cover test-image sampling only
- Only 1000 updates; convergence and generalization are not established
- Spatial ablations are deferred; this comparison does not establish their benefit
