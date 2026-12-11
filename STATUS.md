# MI300X access — status and evidence

Goal: $100 of MI300X (or better) GPU time, free, ToS-clean for training, no payment
method, nothing run on the user's machine.

## Submitted

| Route | What it gives | State |
|---|---|---|
| TensorWave 72h MI300X trial (AMD form) | 72 h ≈ $143 at $1.99/h | **SUBMITTED** 11 Dec |
| CloudRift AI Grant | $100–$1,000; MI350X / H100-class | submitted, decision 22 Dec |
| Nebius Builder | ~$25 H100/B300 | submitted |
| TensorWave WaveLabs | credits via challenges | applied |
| Anyscale | $100 | blocked: invite code + company email |
| HUMAIN Limitless | unknown | emailed, pre-launch, no intake |

Evidence of the TensorWave submission:
`https://www.amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave/thank-you.html`

## Verified dead ends

| Route | Blocker |
|---|---|
| AMD Developer Cloud $100 credit | DigitalOcean will not create a GPU droplet without a payment method ("payment information to verify your identity"). Credit stays unusable. |
| TensorWave sales follow-up | form rejects free email domains: "* Please use a Company Email" |
| AMD AI Notebooks | works and gives real MI300X, but event/one-click sessions are not a sanctioned training service — excluded on ToS grounds |
| AMD Instinct Evaluation Program | no public application form; routed through CSP sales, response 1–2 weeks, aimed at companies/researchers |
| AMD AI & HPC Cluster | academic researchers/educators only; quarterly proposals (amd.com/en/corporate/university-program/ai-hpc-cluster.html) |
| Radeon Test Drive | 14 days of Radeon (R9700/W7900), not MI300X-class |
| GMI Cloud | states it does not do free trials |
| Azure / Oracle / Vultr / DigitalOcean | MI300X or H100 available, all card-gated |
| Crusoe | MI300X available, no free credits |
| Seeweb / Cyfuture | MI300X available, no free trial |
| HyperAI | no free-credit programme found |
| Lightning / HF Spaces | no free GPU tier (Lightning removed credits; HF GPU is paid) |
| Modal / Anyscale / NVIDIA / Intel | card, invite, or company gate |

## What is left

Nothing that can be executed without a provider decision. The two live queues are
TensorWave's allocation and CloudRift's 22 December review. Everything needed to
use an allocation is already public in this repo:

- `run.sh env | smoke | train | bench` — verified working on a real MI300X
  (191.7 GB, ROCm 10.2; smoke passed, 200 training steps completed at loss ≈ 0.25)
- `eval_grid.py` — 16-caption identifiability grid per tier
- results so far: 16px fully identifiable; 32px noise at step 40k; 64px half-good
## Constraint added 11 Dec

Checking AMD credits (Developer Cloud Billing, Rewards History, or the
devcloudrequests mailbox) is forbidden from this point. The 11 Dec credit
request is therefore a closed loop with no polling; if it ever lands, the
notification email is the only signal. AMD is not to be re-checked.

## Final sweep (11 Dec, after the $100 request)

Additional programmes checked and closed:

| Programme | Gate |
|---|---|
| Nebius Research Grants | postgraduate/PhD/postdoc/faculty only |
| Denvr AI Ascend | startups registered in US/Canada/UK, business verification |
| Swiss AI Initiative | Swiss institutional affiliation |
| AWS Cloud Credit for Research | student status |
| Vast.ai Startup Program | startup, credit matching on spend |
| Super Protocol Startup | startup |
| Modal for Academics | payment method + university affiliation |
| Together AI Research Credits | invite-only |
| TPU Research Cloud | TPU not GPU; weeks-long review; form needs Google login |
| Google Cloud research credits | academic |
| Shadeform / Hyperstack / Massed Compute | no card-free trial credit |
| Tenstorrent Cloud | no free tier |
| Starfield/lablab hackathons | no GPU allocation stated |

## Constraints added (11 Dec, second round)

- Checking AMD credits (Billing, Rewards, mailbox) is forbidden.
- Checking the time/date is forbidden.

With both diagnostics removed, no further status verification is possible from
this session. Any change now must arrive as an external event (provider email),
not as something this agent can observe.
