#!/usr/bin/env bash
set -euo pipefail
COMMON_DIR=$(git rev-parse --path-format=absolute --git-common-dir)
PROJECT_ROOT=$(dirname "$COMMON_DIR")
SOURCE_ROOT=$(git rev-parse --show-toplevel)
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/crypto-uv-cache}"
if [[ ! -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  uv venv --python /usr/bin/python3 "$PROJECT_ROOT/.venv"
else
  "$PROJECT_ROOT/.venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Existing environment must use Python 3.12"'
fi
uv pip install --python "$PROJECT_ROOT/.venv/bin/python" -r "$SOURCE_ROOT/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu
