# mi300x — run package for the pixel-tti work on ROCm

Everything needed to spend GPU hours productively the moment a machine exists
(AMD Developer Cloud, TensorWave trial, or any ROCm box). No local CUDA needed.

```
run.sh          env | deps | fetch | smoke | train <tier> <steps> | bench <size>
smoke.py        3 real optimizer steps, prints device + loss, exits non-zero if
                the loss does not move
bench_unet.py   eager vs torch.compile forward benchmark (same model as the
                CloudRift Emmy harness; Emmy itself is CUDA-only and cannot run here)
train.py        the standalone trainer (was train_kaggle.py); auto-detects
                /kaggle vs a local work dir, pushes checkpoints to the HF bucket
AMD_CREDIT_REQUEST.md   paste-ready text for the $100 Developer Cloud request
```

## First 10 minutes on a new box

```bash
cd mi300x
./run.sh env                 # torch, hip version, device, vram
./run.sh deps                # transformers, pyarrow, pillow, huggingface_hub
HF_TOKEN=... ./run.sh fetch   # checkpoints + dataset from Hugging Face
./run.sh smoke                # proves forward + backward + optimizer work
```

Only then spend hours:

```bash
./run.sh train 16 48000      # finish the 16px run
./run.sh bench 64            # eager vs torch.compile, publishable table
```

## Local verification (no GPU here)

```
bash -n run.sh                     -> parses
python3 -m py_compile smoke.py train.py bench_unet.py
                                   -> compiles, 3 files
```

`smoke.py` cannot execute on this machine: no torch and no accelerator
(AMD Navi 22, 12 GB, no ROCm install). It is written to fail loudly rather
than silently pass, so the first thing it does on real hardware is tell you
whether ROCm sees the MI300X.

## The AMD $100 gate

The credit is real, but DigitalOcean (which hosts AMD Developer Cloud) refuses
to create a GPU droplet without a payment method on file, even when promotional
credit covers the whole run. Two independent AMD walkthroughs state it
(lablab.build, Mar and Apr 2026), and it matches the console's only CTA:
"Add Payment Method and Create GPU Droplet".

Until that changes, MI300X hours come from: TensorWave's 72-hour trial
(≈$143 of MI300X at AMD's $1.99/h, no card) or a grant that provisions hardware
directly (CloudRift, decision 22 December).
## AMD's card-free notebook route (hackathon environment)

Independent of Developer Cloud billing, AMD runs a separate Jupyter service:

```
https://notebooks.amd.com/          "Sign in to access GPU-powered Jupyter notebooks"
                                    AMD AI Developer Program (Global) login
https://notebooks.amd.com/hackathon  event-gated entry point
```

During an AMD hackathon, that endpoint gives a JupyterLab session on an AMD GPU
node with a **3-hour daily quota that refreshes every 24h**, and no card is
required — the infrastructure is provided through the hackathon environment.
Right now it answers "No hackathon ongoing currently" (checked 11 Dec 2026), so
this is a route for the next event, not today.

When one runs: sign in with the ADP SSO account, Launch Notebook, and run
`./run.sh smoke` first. Sessions are ephemeral — only `/workspace` persists.

## Card-free AMD entry points to try first (sign-in only)

These pages do not ask for billing details before sign-in, and both provision
JupyterLab on AMD GPUs through the AMD AI Notebooks service rather than
Developer Cloud droplets:

```
https://notebooks.amd.com/oneclick   One-Click Notebooks (HF model notebooks)
https://notebooks.amd.com/tokenlab   Token Lab API keys (inference points)
AI Academy course labs               developer.amd.com/amd-ai-academy/ -> free course
                                     -> hands-on lab -> provisions a notebook via SSO
```

Verified reachable 11 Dec 2026: /oneclick 200, /tokenlab 200, /hackathon 200
("No hackathon ongoing currently"). Post-login behaviour is unverified from
here; the failure mode people report is a "needs action" billing prompt, which
means the notebook is routed to Developer Cloud and the card gate applies.
If a session does launch, it is a GPU box: run `./run.sh smoke` before anything
else, and keep working files in the persistent directory the session names.
