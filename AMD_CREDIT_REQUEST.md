# AMD Developer Cloud credit request — paste-ready

The program offers two separate things and it is easy to take the wrong one:

- **Token Lab** — 5,000 inference points, no request needed. Takes effect immediately.
- **AMD Developer Cloud** — $100 of MI300X hours, needs a request under Member Perks.

Activating Token Lab does not obviously consume the Developer Cloud offer; the
programme text frames it as "choose one introductory credit option", and Token
Lab is listed separately with "no credit request needed". So submit the request
even if Token Lab is already active.

Path: `developer.amd.com` -> Member Perks -> Request Cloud Credits

## Fields

Affiliation
```
Independent developer
```

Job function
```
Software Engineer (ML)
```

Intended use
```
Fine-tuning small language models: SFT, LoRA and preference tuning on 0.5B-9B
open bases, run as batches of short jobs, with evaluation and checkpointing.
I also train pixel-art diffusion UNets from scratch (16/32/64px) and maintain a
forward-pass benchmark harness for them. The credit would finish those models
and produce a published ROCm benchmark (eager vs torch.compile) on MI300X.
Roughly 15-20 GPU-hours for the model work and the benchmark, with the rest for
a series of fine-tuning runs.
```

Public profile
```
https://github.com/minasfostieris-ui
```

Supporting links
```
https://github.com/minasfostieris-ui/emmy-bench
https://huggingface.co/minas2025/pixel-tti-checkpoints
https://ohmyllm.vercel.app
```

## What happens after approval

```
1. email with activation link -> devcloud.amd.com
2. Billing -> Credits tab shows $100 (the main balance shows $0.00; that is normal)
3. GPU Droplet -> MI300X 1x -> $1.99/h -> ~50 hours
4. DigitalOcean requires a payment method on file before the droplet can be
   created, even when credits cover the whole run. That is the remaining gate.
```