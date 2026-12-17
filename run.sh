#!/usr/bin/env bash
# One-command setup + run for a fresh MI300X (ROCm) box.
#
#   ./run.sh env              what hardware/torch do we have
#   ./run.sh fetch            pull checkpoints + dataset from Hugging Face
#   ./run.sh smoke           3 real optimizer steps, ~1 min
#   ./run.sh train 16 48000  continue the 16px run for N steps
#   ./run.sh bench 64         eager vs torch.compile forward benchmark
#
# Everything is idempotent. Training pushes checkpoints to the HF bucket
# every 500 steps, so a dead session costs minutes.
set -euo pipefail
cd "$(dirname "$0")"

STAGE="${1:-env}"
shift || true

PY="${PYTHON:-python3}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"

case "$STAGE" in
  env)
    $PY - <<'PY'
import torch, sys
print("python", sys.version.split()[0])
print("torch", torch.__version__, "hip", torch.version.hip, "cuda", torch.version.cuda)
print("accelerator visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("device", p.name, f"{p.total_memory/1024**3:.1f} GB")
PY
    command -v rocm-smi >/dev/null && rocm-smi --showproductname || echo "rocm-smi not on PATH"
    ;;

  deps)
    $PY -m pip install -q --upgrade pip
    $PY -m pip install -q transformers pyarrow pillow numpy huggingface_hub
    ;;

  fetch)
    $PY - <<'PY'
import os, pathlib
from huggingface_hub import snapshot_download, hf_hub_download
tok = os.environ.get("HF_TOKEN") or None
work = pathlib.Path(os.environ.get("PIXELTTI_WORK") or (
    "/kaggle/working" if pathlib.Path("/kaggle").exists() else "/tmp/pixeltti"))
patterns = {"16": "v6/16/*.parquet", "32": "v5/32/*.parquet", "64": "v5/64/*.parquet"}
for tier, pat in patterns.items():
    print("dataset", tier, pat)
    snapshot_download("minas2025/pixel-tti-3m-native", repo_type="dataset",
                      allow_patterns=[pat], token=tok, local_dir=str(work / "data"), max_workers=8)
for name in ("pixel_unet16", "pixel_unet32", "pixel_unet64"):
    print("checkpoint", name)
    try:
        hf_hub_download("minas2025/pixel-tti-checkpoints", f"checkpoints/{name}.pt",
                        token=tok, local_dir=str(work / "pub"))
    except Exception as e:
        print("  miss", repr(e)[:90])
print("done ->", work)
PY
    ;;

  smoke)
    $PY smoke.py --steps 3
    ;;

  train)
    TIER="${1:-16}"; STEPS="${2:-2000}"
    $PY train.py --tier "$TIER" --steps "$STEPS"
    ;;

  bench)
    SIZE="${1:-64}"
    $PY bench_unet.py --size "$SIZE" --batch 8 --iters 30 --backend all
    ;;

  *)
    echo "unknown stage: $STAGE" >&2
    sed -n '2,12p' "$0" >&2
    exit 2
    ;;
esac