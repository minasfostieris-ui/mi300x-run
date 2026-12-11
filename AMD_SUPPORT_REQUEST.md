# Request: provision the $100 Developer Cloud credit without a payment method

Send to: **devcloudrequests@amd.com**
Subject: **$100 introductory credit — GPU droplet blocked by payment-method requirement**

Hello,

I am an AMD AI Developer Program member (account email: minasfostieris@gmail.com,
GitHub: https://github.com/minasfostieris-ui). I requested the $100 AMD Developer
Cloud introductory credit, and I am trying to use it for training and
fine-tuning work on MI300X.

The credit is not usable for me because the Developer Cloud console will not
create a GPU droplet without a payment method on file:

- The "Create GPU Droplet" screen shows a single CTA: "Add Payment Method and
  Create GPU Droplet".
- DigitalOcean's platform requires a valid payment method before any GPU
  droplet can be created, even when promotional credit covers the full cost.
  This is documented in AMD's own hackathon walkthroughs (lablab.build, March
  and April 2026): "the platform requires a valid payment method on file, even
  if your $100 credits will cover everything". DigitalOcean's own support page
  states why: "We use payment information to verify your identity, which allows
  us to keep DigitalOcean safe against spammers and bots." The card is an
  identity check, not a charge.
- AMD's Developer Cloud FAQ, however, describes the no-card case as supported:
  "if your credit expires and you have no active payment method on file, your
  AMD GPU VM will be destroyed" — which implies a credit-funded VM can exist
  without a payment method until the credit is exhausted.

I am an independent developer and I do not want to attach billing details to
the account. Could you either:

1. provision the $100 credit on an account that can launch a GPU droplet
   without a payment method, or
2. confirm whether any identity verification exists that does not require a
   card, given that DigitalOcean describes the payment method as identity
   verification rather than billing, or
3. confirm in writing that a payment method is mandatory for all GPU droplets,
   in which case I will stop trying to use the credit.

Workload, for context: fine-tuning small language models (SFT/LoRA on 0.5B-9B
bases) and training pixel-art diffusion UNets from scratch, plus a published
ROCm benchmark (eager vs torch.compile) on MI300X. Public work:

- https://github.com/minasfostieris-ui/mi300x-run
- https://huggingface.co/minas2025/pixel-tti-checkpoints

Thank you,
Minas Fostieris

---

## Notes before sending

- Send from the address on the AMD account, so the request matches the identity
  that holds the credit.
- If a ticket number comes back, keep it; the 30-day clock only starts at
  activation, not at this email.
- If the answer is "a card is mandatory", that is a definitive close on the
  card-free AMD route, and the remaining options are TensorWave's 72-hour trial
  and CloudRift (22 December).