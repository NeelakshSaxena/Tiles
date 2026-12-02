# Linux / RunPod equivalent of scripts/activate.ps1.   Usage:  source scripts/activate.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="$ROOT/.cache"
export PIP_CACHE_DIR="$CACHE/pip" HF_HOME="$CACHE/huggingface" TORCH_HOME="$CACHE/torch"
export TRITON_CACHE_DIR="$CACHE/triton" XDG_CACHE_HOME="$CACHE" TMPDIR="$CACHE/tmp"
export PIP_REQUIRE_VIRTUALENV=true PYTHONUTF8=1
# No implicit network fetches (DECISIONS D-016); for an approved download: HF_HUB_OFFLINE=0 python ...
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TMPDIR"
source "$ROOT/venv/bin/activate"
echo "Tiles venv active. Caches -> $CACHE"
