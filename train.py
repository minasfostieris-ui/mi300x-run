"""Train the pixel-tti UNets on a free Kaggle GPU (T4/P100), no card required.

Kaggle quickstart
-----------------
1. New Notebook -> Settings -> Accelerator -> GPU T4 x2 (or P100), Internet on.
2. Add-ons -> Secrets -> add HF_TOKEN = <your huggingface token with write access>.
3. Paste this file into a cell, or save it as train_kaggle.py and run:
       !python train_kaggle.py --tier 32 --steps 40000
4. Sessions cap at 12 h and the weekly quota is 30 h. Checkpoints are pushed to
   the HF bucket every 500 steps, so a dead session costs minutes, not hours.

Design notes
------------
* T4 has 16 GB, so batch 16 with 3-step gradient accumulation replaces the
  Blackwell's batch 48. Effective batch is the same, LR schedule unchanged.
* fp16 autocast everywhere; CLIP text encoder frozen and cast once.
* Caption embeddings are cached per unique caption when the vocabulary is small
  (32/64px tiers), which is where most of the step time went on the 6000.
"""
import argparse
import collections
import io
import json
import math
import os
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import pyarrow.parquet as pq
from transformers import CLIPTextModel, CLIPTokenizer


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


WORK = pathlib.Path(os.environ.get('PIXELTTI_WORK') or (
    '/kaggle/working' if pathlib.Path('/kaggle').exists() else '/tmp/pixeltti'))
WORK.mkdir(parents=True, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
REPO = 'minas2025/pixel-tti-3m-native'
MODEL_REPO = 'minas2025/pixel-tti-3m-checkpoints'
BUCKET = 'minas2025/pixel-unet-ckpt'


def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        import os
        return os.environ.get('HF_TOKEN') or None


def fetch_data(tier, token):
    from huggingface_hub import snapshot_download
    patterns = {
        '16': 'v6/16/*.parquet',
        '32': 'v5/32/*.parquet',
        '64': 'v5/64/*.parquet',
    }[tier]
    root = snapshot_download(REPO, repo_type='dataset', allow_patterns=[patterns],
                             token=token, local_dir=str(WORK / 'data'), max_workers=8)
    return sorted(pathlib.Path(root).glob(patterns.split('*')[0].strip('/') + '/*.parquet'))


def fetch_ckpt(tier, token):
    import re
    import shutil
    from huggingface_hub import hf_hub_download
    name = {'16': 'pixel_unet16', '32': 'pixel_unet32', '64': 'pixel_unet64'}[tier]
    dst = WORK / f'{name}_init.pt'
    if dst.exists():
        return dst
    if token:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            pat = re.compile(rf'(^|/)kaggle_{tier}_(\d+)\.pt$')
            best = None
            for f in api.list_bucket_tree(BUCKET, prefix='checkpoints/', recursive=True):
                m = pat.search(getattr(f, 'path', '') or '')
                if m and (best is None or int(m.group(2)) > best[0]):
                    best = (int(m.group(2)), getattr(f, 'path'))
            if best:
                tmp = WORK / f'kaggle_{tier}_resume.pt'
                tmp.unlink(missing_ok=True)
                api.download_bucket_files(BUCKET, files=[(best[1], str(tmp))], token=token)
                if tmp.exists() and tmp.stat().st_size > 0:
                    shutil.move(str(tmp), str(dst))
                    print('init from bucket', best[1], flush=True)
                    return dst
        except Exception as e:
            print('bucket resume miss', repr(e)[:90], flush=True)
    try:
        pub = hf_hub_download('minas2025/pixel-tti-checkpoints', f'checkpoints/{name}.pt',
                              token=token, local_dir=str(WORK / 'pub'))
        shutil.copy(pub, dst)
        print('init from public', name, flush=True)
        return dst
    except Exception as e:
        print('public ckpt miss', repr(e)[:90], flush=True)
    if token:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        for candidate in (f'checkpoints/{name}_v2.pt', f'checkpoints/{name}_v4.pt', f'checkpoints/{name}.pt'):
            try:
                api.download_bucket_files(BUCKET, files=[(candidate, str(dst))], token=token)
                print('init from', candidate, flush=True)
                return dst
            except Exception as e:
                print('miss', candidate, repr(e)[:80], flush=True)
    print('no checkpoint, training from scratch', flush=True)
    return None


def push(api, path, tier, step):
    if api is None:
        return
    try:
        api.batch_bucket_files(BUCKET, add=[(str(path), f'checkpoints/kaggle_{tier}_{step}.pt')])
        print('pushed', step, flush=True)
    except Exception as e:
        print('push failed', repr(e)[:120], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['16', '32', '64'], required=True)
    ap.add_argument('--steps', type=int, default=40000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--accum', type=int, default=3)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--maxlen', type=int, default=0)
    ap.add_argument('--push-every', type=int, default=500)
    ap.add_argument('--run-steps', type=int, default=0,
                    help='stop after N steps this session (0 = run to --steps)')
    args = ap.parse_args()

    size = int(args.tier)
    base = {'16': 128, '32': 96, '64': 144}[args.tier]
    maxlen = args.maxlen or (32 if size == 16 else 77)

    token = hf_token()
    from huggingface_hub import HfApi
    api = HfApi(token=token) if token else None

    shards = fetch_data(args.tier, token)
    imgs, caps = [], []
    for f in shards:
        d = pq.read_table(f, columns=['image', 'caption']).to_pydict()
        for raw, cap in zip(d['image'], d['caption']):
            imgs.append(raw['bytes'] if isinstance(raw, dict) else raw)
            caps.append(cap)
    print('rows', len(imgs), flush=True)

    freq = collections.Counter(c.split(',')[0].strip().lower() for c in caps)
    w = [1.0 / (freq[c.split(',')[0].strip().lower()] ** 0.5) for c in caps]

    torch.manual_seed(0); random.seed(0)
    tokz = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    txt = CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32').to(DEV).eval()
    for p in txt.parameters():
        p.requires_grad_(False)

    emb = None
    uniq = sorted(set(caps)) if len(set(caps)) < 8000 else None
    if uniq is not None:
        with torch.no_grad():
            parts = []
            for i in range(0, len(uniq), 128):
                tt = tokz(uniq[i:i + 128], padding='max_length', truncation=True,
                          max_length=maxlen, return_tensors='pt').to(DEV)
                parts.append(txt(**tt).last_hidden_state.half().cpu())
            emb = torch.cat(parts)
        vocab = {c: i for i, c in enumerate(uniq)}
        words = [vocab[c] for c in caps]
        print('caption cache', tuple(emb.shape), flush=True)

    model = UNet(size, base=base).to(DEV)
    init = fetch_ckpt(args.tier, token)
    start = 0
    if init is not None:
        blob = torch.load(init, map_location=DEV, weights_only=False)
        model.load_state_dict(blob['model'])
        start = int(blob.get('step', 0))
    if start >= args.steps:
        print(f'no steps to run: loaded step {start} >= --steps {args.steps}', flush=True)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    if start > 0:
        lr_now = 2e-5 + 0.5 * (args.lr - 2e-5) * (1 + math.cos(math.pi * start / args.steps))
        for g in opt.param_groups:
            g['initial_lr'] = args.lr
            g['lr'] = lr_now
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps, eta_min=2e-5, last_epoch=start)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEV == 'cuda'))

    B = args.batch
    t0 = time.time(); run = 0.0
    out = WORK / f'kaggle_{args.tier}.pt'
    stop = args.steps if not args.run_steps else min(args.steps, start + args.run_steps)
    for step in range(start + 1, stop + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            idx = random.choices(range(len(imgs)), weights=w, k=B)
            xs = []
            for i in idx:
                im = Image.open(io.BytesIO(imgs[i])).convert('RGBA')
                c = Image.new('RGBA', im.size, (200, 200, 200, 255)); c.alpha_composite(im)
                xs.append(torch.from_numpy(np.array(c.convert('RGB').resize((size, size), Image.NEAREST))).float() / 127.5 - 1)
            x0 = torch.stack(xs).to(DEV).permute(0, 3, 1, 2)
            if emb is not None:
                ci = [0 if random.random() < 0.1 else words[i] for i in idx]
                ctx = emb[torch.tensor(ci)].to(DEV).float()
            else:
                bc = ['' if random.random() < 0.1 else caps[i] for i in idx]
                with torch.no_grad():
                    tt = tokz(bc, padding='max_length', truncation=True, max_length=maxlen, return_tensors='pt').to(DEV)
                    ctx = txt(**tt).last_hidden_state
            noise = torch.randn_like(x0)
            t = torch.rand(B, device=DEV)
            xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * noise
            with torch.autocast('cuda', dtype=torch.float16, enabled=(DEV == 'cuda')):
                pred = model(xt, t, ctx)
            loss = F.mse_loss(pred.float(), noise - x0) / args.accum
            scaler.scale(loss).backward()
            run = 0.9 * run + 0.1 * float(loss.item()) * args.accum
        scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(0.999).add_(v.detach().float(), alpha=0.001)
        if step % 50 == 0:
            print(f'step {step} loss {run:.4f} {step/max(1e-6, time.time()-t0):.2f}/s', flush=True)
        if step % args.push_every == 0:
            torch.save({'model': model.state_dict(), 'ema': ema, 'step': step}, out)
            push(api, out, args.tier, step)
    torch.save({'model': model.state_dict(), 'ema': ema, 'step': stop}, out)
    push(api, out, args.tier, stop)
    print('DONE', args.tier, stop, flush=True)


if __name__ == '__main__':
    main()