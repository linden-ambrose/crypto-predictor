#!/usr/bin/env bash
set -euo pipefail
COMMON_DIR=$(git rev-parse --path-format=absolute --git-common-dir)
PROJECT_ROOT=$(dirname "$COMMON_DIR")
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/crypto-uv-cache}"
if [[ ! -x "$PROJECT_ROOT/.venv-backbone/bin/python" ]]; then
 uv venv --python /usr/bin/python3 "$PROJECT_ROOT/.venv-backbone"
fi
printf '%s\n' "$PROJECT_ROOT/.venv-gpu/lib/python3.12/site-packages" > "$PROJECT_ROOT/.venv-backbone/lib/python3.12/site-packages/shared_gpu_runtime.pth"
"$PROJECT_ROOT/.venv-backbone/bin/python" -c 'import torch; assert torch.__version__ == "2.7.1+cu128"'
uv pip install --no-deps --python "$PROJECT_ROOT/.venv-backbone/bin/python" transformers==4.51.3 accelerate==1.6.0 bitsandbytes==0.50.2 safetensors==0.5.3 huggingface_hub==0.36.0 hf_xet==1.2.0 tokenizers==0.21.1 regex==2024.11.6 psutil==7.0.0 certifi==2026.7.22 charset-normalizer==3.5.2 filelock==4.1.1 fsspec==2026.9.0 idna==3.20 packaging==26.3 pyyaml==6.0.3 requests==2.34.2 tqdm==4.70.1 urllib3==2.8.0
