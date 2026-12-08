#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results vendor weights configs
python3 -m venv .venv
# Optionally reuse a caller-supplied Python 3.12 CUDA environment read-only.
if [[ -n "${SPATIAL_SHARED_CUDA_SITE:-}" ]]; then
  site_dir=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$SPATIAL_SHARED_CUDA_SITE" > "$site_dir/shared_cuda.pth"
else
  .venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
fi
.venv/bin/python -m pip install --disable-pip-version-check 'diffusers==0.32.2' 'transformers==4.46.3' 'accelerate==1.1.1' 'huggingface_hub==0.27.1' 'lpips==0.1.4' 'pytorch-lightning==2.5.0' 'webdataset==0.2.111' 'torch-ema==0.3' 'gdown' 'einops' 'torchdiffeq' 'fire' 'braceexpand' 'ipdb' 'colored-traceback' 'lmdb' 'libarchive-c' 'scikit-image' 'pytest'
.venv/bin/python -m pip install --disable-pip-version-check easydict prefetch_generator tensorboard wandb timm==0.9.16 kornia torch-fidelity peft==0.9.0
git clone https://github.com/gojasper/LBM.git vendor/LBM
git -C vendor/LBM checkout cafebc46a9ac16dcc61691d289cc4676b5c75380
git clone https://github.com/NVlabs/I2SB.git vendor/I2SB
git -C vendor/I2SB checkout 1ffdfaaf05495ef883ece2c1fe991b3049f814cc
.venv/bin/python -m pip freeze > results/environment-20261207.txt
.venv/bin/python -c 'import torch,diffusers,transformers; print(torch.__version__,diffusers.__version__,transformers.__version__); print(torch.cuda.get_device_name(0))'
.venv/bin/python -m pip install --target .cache/flux-deps --no-deps sentencepiece==0.2.0 peft==0.13.2
touch logs/BOOTSTRAP_COMPLETE
