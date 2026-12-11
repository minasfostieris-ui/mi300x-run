"""Render a fixed caption grid for a tier, for visual identifiability checks.

    python eval_grid.py --tier 16 --scale 16 --out grids/16.png
    python eval_grid.py --tier 32 --ckpt /workspace/mi300x-run/kaggle_32.pt --n 4

Sixteen captions, four samples each by default. Save the grid plus a .txt
sidecar listing the caption order, so results stay comparable across runs.
"""
import argparse
import pathlib

import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer

from model import UNet

REPO = "minas2025/pixel-tti-checkpoints"
FILES = {
    "16": ("checkpoints/pixel_unet16.pt", 16, 128),
    "32": ("checkpoints/pixel_unet32.pt", 32, 96),
    "64": ("checkpoints/pixel_unet64.pt", 64, 144),
    "64aug": ("checkpoints/pixel_unet64_aug.pt", 64, 144),
}

PROMPTS = [
    "a red apple", "a green tree", "a blue car", "a cat",
    "a dog", "a house", "a sword", "a mushroom",
    "a yellow star", "a heart", "a fish", "a bird",
    "a flower", "a key", "a cup", "a skull",
]


def load(tier, ckpt, dev, weights="ema"):
    path, size, base = FILES[tier]
    local = ckpt or hf_hub_download(REPO, path)
    ck = torch.load(local, map_location=dev, weights_only=False)
    model = UNet(size, base=base).to(dev).eval()
    state = (ck.get("ema") if weights == "ema" else None) or ck["model"]
    model.load_state_dict(state)
    tokz = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    txt = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    return model, tokz, txt, size, ck.get("step")


@torch.no_grad()
def sample(model, tokz, txt, prompts, size, steps, cfg, dev, maxlen):
    n = len(prompts)
    tt = tokz(prompts, padding="max_length", truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
    ctx = txt(**tt).last_hidden_state
    u = tokz([""] * n, padding="max_length", truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
    unc = txt(**u).last_hidden_state
    x = torch.randn(n, 3, size, size, device=dev)
    for i in range(steps):
        t = 1.0 - i / steps
        tv = torch.full((n,), t, device=dev)
        v = model(x, tv, ctx)
        vu = model(x, tv, unc)
        x = x - (vu + cfg * (v - vu)) / steps
    return ((x.clamp(-1, 1) + 1) * 127.5).byte().cpu().permute(0, 2, 3, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="16", choices=list(FILES))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--out", default="grid.png")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model, tokz, txt, size, step = load(args.tier, args.ckpt, dev, args.weights)
    maxlen = 32 if args.tier == "16" else 77

    rows = []
    for cap in PROMPTS:
        arr = sample(model, tokz, txt, [cap] * args.n, size, args.steps, args.cfg, dev, maxlen)
        rows.append(arr)

    s = size * args.scale
    grid = Image.new("RGB", (args.n * s, len(PROMPTS) * s), (18, 18, 22))
    for r, arr in enumerate(rows):
        for k in range(args.n):
            grid.paste(Image.fromarray(arr[k]).resize((s, s), Image.NEAREST), (k * s, r * s))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    out.with_suffix(".txt").write_text("\n".join(f"{i+1:02d} {c}" for i, c in enumerate(PROMPTS)) + "\n")
    print(f"{out}  {grid.size[0]}x{grid.size[1]}  tier {args.tier}  step {step}  {dev}")


if __name__ == "__main__":
    main()