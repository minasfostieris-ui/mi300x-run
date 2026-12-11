#!/usr/bin/env python3
"""Generate pixel art locally from the published pixel-tti checkpoints.

Runs on CPU or CUDA. No cloud, no account, no GPU service.

    python pixel_gen.py --prompt "a knight holding a sword" --tier 32 --n 4
    python pixel_gen.py --prompt "mushroom" --tier 16 --n 8 --steps 100 --cfg 2.0
    python pixel_gen.py --prompt "castle" --tier 64 --n 2 --scale 6 --out castle.png
"""
import argparse
import pathlib
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer

REPO = 'minas2025/pixel-tti-3m-checkpoints'
FILES = {
    '16': ('checkpoints/pixel_unet16.pt', 16, 128),
    '32': ('checkpoints/pixel_unet32.pt', 32, 96),
    '64': ('checkpoints/pixel_unet64.pt', 64, 144),
    '64aug': ('checkpoints/pixel_unet64_aug.pt', 64, 144),
}
ORIENT = re.compile(r',?\s*facing [a-z\- ]+$', re.I)


class Attn(nn.Module):
    def __init__(self, ch, ctx=256, heads=4):
        super().__init__()
        self.h = heads
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Linear(ctx, ch)
        self.v = nn.Linear(ctx, ch)
        self.o = nn.Conv2d(ch, ch, 1)

    def forward(self, x, ctx):
        n, c, h, w = x.shape
        q = self.q(x).view(n, self.h, c // self.h, h * w).permute(0, 1, 3, 2)
        k = self.k(ctx).view(n, -1, self.h, c // self.h).permute(0, 2, 1, 3)
        v = self.v(ctx).view(n, -1, self.h, c // self.h).permute(0, 2, 1, 3)
        a = F.scaled_dot_product_attention(q, k, v)
        return x + self.o(a.permute(0, 1, 3, 2).reshape(n, c, h, w))


class Block(nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(t)[:, :, None, None]
        return self.c2(F.silu(self.n2(h)))


class UNet(nn.Module):
    def __init__(self, size, base=None, temb=256):
        super().__init__()
        base = base or (64 if size <= 16 else 96 if size == 32 else 112)
        self.tmlp = nn.Sequential(nn.Linear(256, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.ctx = nn.Linear(512, 256)
        self.inp = nn.Conv2d(3, base, 3, padding=1)
        self.d1 = Block(base, base, temb); self.a1 = Attn(base)
        self.d2 = Block(base, base * 2, temb); self.a2 = Attn(base * 2)
        self.d3 = Block(base * 2, base * 4, temb); self.a3 = Attn(base * 4)
        self.mid = Block(base * 4, base * 4, temb)
        self.u3 = Block(base * 6, base * 2, temb); self.ua3 = Attn(base * 2)
        self.u2 = Block(base * 3, base, temb); self.ua2 = Attn(base)
        self.out = nn.Conv2d(base, 3, 3, padding=1)
        self.down = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, x, t, ctx):
        t = self.tmlp(torch.cat([torch.sin(t[:, None] * torch.arange(128, device=x.device)),
                                 torch.cos(t[:, None] * torch.arange(128, device=x.device))], 1))
        ctx = self.ctx(ctx)
        h1 = self.a1(self.d1(self.inp(x), t), ctx)
        h2 = self.a2(self.d2(self.down(h1), t), ctx)
        h3 = self.a3(self.d3(self.down(h2), t), ctx)
        m = self.mid(h3, t)
        u3 = self.ua3(self.u3(torch.cat([self.up(m), h2], 1), t), ctx)
        u2 = self.ua2(self.u2(torch.cat([self.up(u3), h1], 1), t), ctx)
        return self.out(u2)


def load(tier, dev):
    path, size, base = FILES[tier]
    local = hf_hub_download(REPO, path)
    ck = torch.load(local, map_location=dev, weights_only=False)
    model = UNet(size, base=base).to(dev).eval()
    model.load_state_dict(ck.get('ema') or ck['model'])
    tokz = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    txt = CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32').to(dev).eval()
    return model, tokz, txt, size


@torch.no_grad()
def generate(prompt, tier='32', n=4, steps=80, cfg=2.0, seed=None, dev='cpu', maxlen=77):
    model, tokz, txt, size = load(tier, dev)
    if seed is not None:
        torch.manual_seed(int(seed))
    prompts = [prompt] * n
    tt = tokz(prompts, padding='max_length', truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
    ctx = txt(**tt).last_hidden_state
    u = tokz([''] * n, padding='max_length', truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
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
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--tier', default='32', choices=list(FILES))
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--steps', type=int, default=80)
    ap.add_argument('--cfg', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--out', default='pixel.png')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    arr = generate(args.prompt, args.tier, args.n, args.steps, args.cfg, args.seed, dev,
                   maxlen=32 if args.tier == '16' else 77)
    size = arr.shape[1]
    cols = min(4, args.n)
    rows = (args.n + cols - 1) // cols
    s = size * args.scale
    grid = Image.new('RGB', (cols * s, rows * s), (22, 22, 28))
    for k in range(args.n):
        grid.paste(Image.fromarray(arr[k]).resize((s, s), Image.NEAREST), ((k % cols) * s, (k // cols) * s))
    grid.save(args.out)
    print(f'{args.out}  {grid.size[0]}x{grid.size[1]}  tier {args.tier}  {"cuda" if dev == "cuda" else "cpu"}')


if __name__ == '__main__':
    main()