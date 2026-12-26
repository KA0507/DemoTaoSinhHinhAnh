#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"

mkdir -p .cache/pip .cache/huggingface .cache/torch checkpoints models outputs

echo "=== [1/5] Creating virtual environment (.venv) ==="
if [ ! -x ".venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
PY="$PWD/.venv/bin/python"
"$PY" -m pip install --upgrade pip

echo "=== [2/5] Installing PyTorch CUDA ==="
"$PY" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "$TORCH_INDEX_URL"

echo "=== [3/5] Installing Python dependencies ==="
"$PY" -m pip install -r requirements.txt

echo "=== [4/5] Cloning & patching vendor repos (GP-VTON + FASHN v1.5) ==="
"$PY" scripts/setup_vendor.py
"$PY" -m pip install --no-deps -e vendor/fashn-vton-1.5
"$PY" -m pip install --no-deps fashn-human-parser==0.1.1

echo "=== [5/5] Downloading & verifying base weights (Hugging Face) ==="
"$PY" scripts/download_models.py

echo ""
echo "=== Verifying GPU & assets ==="
"$PY" -c "import json, torch; from app.config import check_all_assets, GPVTON_CKPT_ROOT, CATVTON_RUNS_ROOT, FASHN_ADAPTER_ROOT; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('GP-VTON ckpt:', GPVTON_CKPT_ROOT); print('CatVTON runs:', CATVTON_RUNS_ROOT); print('FASHN adapter:', FASHN_ADAPTER_ROOT); print(json.dumps(check_all_assets(), indent=2))"
echo "Setup completed! Place trained checkpoints in ./checkpoints/ (see README.md) and run ./run_demo.sh"
