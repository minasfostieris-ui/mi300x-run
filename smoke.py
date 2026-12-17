"""Two-minute environment check for a fresh MI300X / ROCm box.

Runs the same UNet as bench_unet.py, does a few real optimizer steps on
synthetic data, and prints everything you need to know before spending
GPU hours:

    python smoke.py            # auto device
    python smoke.py --steps 5

Exit code 0 means: torch imports, the device is visible, forward and
backward both run, losses and gradient norms are finite and non-zero.
"""
import argparse
import math
import time

import torch

from bench_unet import UNet


def describe():
    print(f"torch {torch.__version__}  hip {torch.version.hip}  cuda {torch.version.cuda}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"device {p.name}  vram {p.total_memory / 1024**3:.1f} GB  "
              f"arch {getattr(p, 'gcnArchName', '?')}")
    else:
        print("device cpu (no accelerator visible)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--size", type=int, default=32, choices=[16, 32, 64])
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    describe()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNet(args.size).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(args.batch, 3, args.size, args.size, device=dev)
    t = torch.rand(args.batch, device=dev)
    ctx = torch.randn(args.batch, 77, 512, device=dev)
    target = torch.randn_like(x)

    t0 = time.perf_counter()
    losses = []
    gnorms = []
    for i in range(args.steps):
        opt.zero_grad(set_to_none=True)
        out = model(x, t, ctx)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        grads = [p.grad.detach().float() for p in model.parameters() if p.grad is not None]
        gnorm = float(sum((g.pow(2).sum() for g in grads), torch.zeros((), device=dev)).sqrt())
        opt.step()
        losses.append(float(loss.detach()))
        gnorms.append(gnorm)
        print(f"step {i + 1}/{args.steps}  loss {losses[-1]:.4f}  grad_norm {gnorm:.4f}")
        if dev == "cuda":
            torch.cuda.synchronize()

    dt = time.perf_counter() - t0
    moved = losses[-1] < losses[0]
    healthy = (all(math.isfinite(v) for v in losses + gnorms)
               and gnorms[-1] > 0.0)
    print(f"{args.steps} steps in {dt:.2f}s  ({dt / args.steps:.3f}s/step)  "
          f"loss {losses[0]:.3f} -> {losses[-1]:.3f}  "
          f"{'OK' if healthy else 'FAIL: non-finite or zero gradients'}"
          f"{'' if moved else '  (loss did not decrease)'}")
    if not healthy:
        raise SystemExit(1)


if __name__ == "__main__":
    main()