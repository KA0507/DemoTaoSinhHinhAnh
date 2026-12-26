#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"

if [ ! -x ".venv/bin/python" ]; then
  echo "Chua tim thay .venv. Hay chay ./setup.sh truoc."
  exit 1
fi

echo "Khoi dong Group 8 Multi-Model VTON Demo tai http://127.0.0.1:8000 ..."
exec .venv/bin/python main.py --host 127.0.0.1 --port 8000
