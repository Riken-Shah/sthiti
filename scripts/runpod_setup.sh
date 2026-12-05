#!/usr/bin/env bash
# Bootstrap a Runpod GPU pod (recommended: B200 180GB, H200 141GB, H100 80GB, or RTX PRO 6000 Blackwell 96GB)
# for exact-upstream WikiBigEdit 10K -> 20K -> 30K+ streams on Qwen/Qwen3.5-0.8B and Qwen/Qwen3.5-4B.
#
# Usage on the pod:
#   bash scripts/runpod_setup.sh
#   bash scripts/runpod_run.sh 0.8b 10000    # then 20000, 30000, 50000...
#   bash scripts/runpod_run.sh 4b   10000    # then 20000, 30000, 50000...

set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
export HF_HOME="${HF_HOME:-/workspace/hf}"
export STHITI_CACHE="${STHITI_CACHE:-/workspace/sthiti-cache}"
mkdir -p "$HF_HOME" "$STHITI_CACHE"

echo "=== GPU & Torch ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available())"

# Keep the pod image's CUDA build of torch intact
echo "torch==$(python3 -c 'import torch; print(torch.__version__)')" > /tmp/constraints.txt

echo "=== Installing sthiti + serve/eval deps + peft + flash-linear-attention ==="
python3 -m pip install -q --upgrade pip
python3 -m pip install -q -c /tmp/constraints.txt -e "$REPO_DIR[serve,test]" huggingface_hub hf_xet peft

# Fast linear-attention kernels for Qwen3.5 (required for full GPU speed)
python3 -m pip install -q -c /tmp/constraints.txt "flash-linear-attention" || \
  python3 -m pip install -q -c /tmp/constraints.txt "fla-core==0.5.0" "flash-linear-attention==0.5.0"

python3 -c "import sthiti, transformers; print('sthiti:', sthiti.__version__, 'transformers:', transformers.__version__)"
python3 -c "import fla; print('fla:', getattr(fla, '__version__', 'installed'))" || echo "WARNING: fla not installed (Qwen3.5 will be slower)"
python3 -m pytest -q "$REPO_DIR/tests"
echo "=== Runpod setup complete ==="
