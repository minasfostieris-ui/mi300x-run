"""Forward-pass benchmark for a pixel-art UNet, eager vs torch.compile vs Emmy.

Emmy compiles inference kernels (torch.compile(..., backend="emmy") under
no_grad), so this measures the sampling forward pass, not backward.

    python bench_unet.py --size 64 --backend eager
    python bench_unet.py --size 64 --backend compile
    python bench_unet.py --size 64 --backend emmy
    python bench_unet.py --size 64 --backend all --iters 50
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        base = base or (128 if size <= 16 else 96 if size == 32 else 144)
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


def build(size, batch, dev):
    model = UNet(size).to(dev).eval()
    x = torch.randn(batch, 3, size, size, device=dev)
    t = torch.rand(batch, device=dev)
    ctx = torch.randn(batch, 77, 512, device=dev)
    return model, x, t, ctx


def timed(fn, iters, warmup, dev):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if dev == 'cuda':
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            ms = start.elapsed_time(end) / iters
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            ms = (time.perf_counter() - t0) * 1000 / iters
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=64, choices=[16, 32, 64])
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--backend', default='all', choices=['eager', 'compile', 'emmy', 'all'])
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, x, t, ctx = build(args.size, args.batch, dev)
    print(f'size {args.size} batch {args.batch} device {dev} torch {torch.__version__}')

    backends = ['eager', 'compile', 'emmy'] if args.backend == 'all' else [args.backend]
    results = {}
    for name in backends:
        try:
            if name == 'eager':
                fn = lambda: model(x, t, ctx)
            elif name == 'compile':
                fn = torch.compile(model, dynamic=False)
            else:
                fn = torch.compile(model, backend='emmy', dynamic=False)
            ms = timed(fn, args.iters, args.warmup, dev)
            results[name] = ms
            print(f'{name:8s} {ms:8.3f} ms/iter   {1000/ms:8.1f} it/s')
        except Exception as e:
            print(f'{name:8s} unavailable: {repr(e)[:160]}')

    if 'eager' in results:
        for k, v in results.items():
            if k != 'eager':
                print(f'{k} vs eager: {results["eager"]/v:.2f}x')


if __name__ == '__main__':
    main()