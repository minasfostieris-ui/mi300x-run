#!/usr/bin/env bash
# One command for the first hour on any fresh GPU (MI300X, RTX 5090, H100...):
#
#   ./first_run.sh 32 500
#
# 1. environment report (device, VRAM, ROCm/CUDA)
# 2. smoke test (3 optimizer steps)
# 3. 32px identifiability grids for BOTH the EMA and raw model weights
#    (this is the EMA-vs-model diagnostic that was never finished on MI300X)
# 4. bounded training run from the public checkpoint
#
# Everything after step 2 needs a real accelerator; on CPU it exits early.
set -euo pipefail
cd "$(dirname "$0")"

TIER="${1:-32}"
RUN="${2:-500}"
PY="${PYTHON:-python3}"
export PIXELTTI_WORK="${PIXELTTI_WORK:-$([ -d /kaggle ] && echo /kaggle/working || echo /tmp/pixeltti)}"

echo "== env"
"$PY" - <<'PY'
import sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__)
print("hip", torch.version.hip, "| cuda", torch.version.cuda, "| accel", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("device", p.name, f"{p.total_memory/1024**3:.1f} GB")
PY

if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "no accelerator visible - stopping before the GPU steps"
  exit 2
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "note: HF_TOKEN unset - training runs, but checkpoints will not be backed up to remote storage"
fi

echo "== deps"
if ! "$PY" -c "import transformers, pyarrow, PIL, numpy, huggingface_hub" 2>/dev/null; then
  echo "installing missing python packages"
  "$PY" -m pip install -q transformers pyarrow pillow numpy huggingface_hub
fi
"$PY" -c "import transformers, pyarrow, PIL, numpy, huggingface_hub; print('deps OK')"

echo "== smoke"
"$PY" smoke.py --steps 10

echo "== grid: tier $TIER, ema weights"
"$PY" eval_grid.py --tier "$TIER" --weights ema --n 4 --scale 8 \
  --out "grids/${TIER}_ema.png" || echo "ema grid failed - continuing"

echo "== grid: tier $TIER, raw model weights"
"$PY" eval_grid.py --tier "$TIER" --weights model --n 4 --scale 8 \
  --out "grids/${TIER}_model.png" || echo "model grid failed - continuing"

echo "== train: tier $TIER, $RUN steps"
"$PY" train.py --tier "$TIER" --steps 200000 --run-steps "$RUN" --batch 64 --accum 1

CKPT="$PIXELTTI_WORK/kaggle_${TIER}.pt"
if [ -f "$CKPT" ]; then
  echo "== grid: tier $TIER, trained checkpoint ($CKPT)"
  "$PY" eval_grid.py --tier "$TIER" --ckpt "$CKPT" --weights ema --n 4 --scale 8 \
    --out "grids/${TIER}_trained_ema.png" || echo "trained grid failed - continuing"
fi