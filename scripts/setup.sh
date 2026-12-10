#!/usr/bin/env bash
# Idempotent environment setup. Does NOT download data or the model.
set -euo pipefail
cd "$(dirname "$0")/.."

# Shared venv in NFS home (identical path on every node; a venv hard-codes its path, so never move it).
# Override with UV_PROJECT_ENVIRONMENT=.venv for a node-local env. LINK_MODE=copy: uv cache and home are on different filesystems.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/omni-embed}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"

command -v uv >/dev/null || { echo "ERROR: uv not found. Install: https://docs.astral.sh/uv/"; exit 1; }
command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg not found (needed for video/audio decoding)."
command -v ffprobe >/dev/null || echo "WARNING: ffprobe not found."
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
else
  echo "WARNING: nvidia-smi not found."
fi

echo "== uv sync --frozen (UV_HTTP_TIMEOUT=$UV_HTTP_TIMEOUT) =="
uv sync --frozen

echo "== check_env =="
uv run python scripts/check_env.py || echo "check_env reported failures (see above)."

cat <<'EOF'

Next steps (manual):
  1. Hugging Face login (run yourself):   uv run hf auth login
     and accept the dataset terms at https://huggingface.co/datasets/HuggingFaceFV/finevideo
  2. Model weights (if missing):          uv run hf download nvidia/omni-embed-nemotron-3b --local-dir omni-embed-nemotron-3b
  3. Dev dataset (~2.1 GB, from FineVideo): uv run python scripts/download_dataset.py --tier dev
  4. Re-check:                            uv run python scripts/check_env.py
  5. Smoke test:                          uv run python scripts/smoke_test.py
EOF
