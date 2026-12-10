#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Ubuntu / Python 3.12 / CUDA 12.6-compatible driver; libarchive must be installed.
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r requirements.txt
mkdir -p logs results/sota/preparation vendor weights .cache
checkout() {
  local url="$1" destination="$2" revision="$3"
  if [[ ! -d "$destination/.git" ]]; then git clone "$url" "$destination"; fi
  if [[ -n "$(git -C "$destination" status --porcelain)" ]]; then
    echo "Refusing to overwrite modified vendor checkout: $destination" >&2
    exit 1
  fi
  git -C "$destination" checkout --detach "$revision"
}
checkout https://github.com/gojasper/LBM.git vendor/LBM cafebc46a9ac16dcc61691d289cc4676b5c75380
checkout https://github.com/NVlabs/I2SB.git vendor/I2SB 1ffdfaaf05495ef883ece2c1fe991b3049f814cc
checkout https://github.com/TencentARC/BrushNet.git .cache/BrushNet 0f9d9e54ca85c40a11a8f0504b4b5b2e7e8fd14d
.venv/bin/python -m pip install --target .cache/brush-deps --upgrade --no-deps transformers==4.40.2 tokenizers==0.19.1 huggingface_hub==0.25.2 accelerate==0.31.0
.venv/bin/python -m pip install --target .cache/pilot-prep-pillow --upgrade --no-deps Pillow==11.3.0
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > .cache/environment.txt
.venv/bin/python scripts/sota/prepare_pilot_assets.py
