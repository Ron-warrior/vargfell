# Free compute / storage options for the Qwen4-35B-A3B GPTQ + eval project

Researched 2027-01-01. Facts come from each provider's own page, fetched that day, unless marked *(3rd-party)* or *(unverified)*.
The workload: BF16 weights about 70 GB, a GPTQ build that ends near 29 GB, and a log-likelihood benchmark of about 2,800 items run on both models. The model is a MoE with about 3B active parameters, so CPU-only eval is slow but possible on a large-RAM box.

What the project needs from a machine:
- **Quantize:** at least about 80 GB of host RAM to hold BF16 (or stream it layer by layer), plus one GPU of 24 GB or more.
- **Eval of BF16:** at least 80 GB of VRAM, or a very large-RAM CPU.
- **Eval of the 29 GB quant:** at least 40–48 GB of VRAM.
- **Storage:** 30–100 GB.

Legend:
- **Card** says whether a credit card is needed.
- **Headless** says whether an agent can launch jobs with a token/API, with no human clicking.
- **Stage** says which part of the project it helps: Q = quantize build, E = benchmark, S = storage/transfer, P = phone-engine (Rust, ARM64) testing.

---

## TL;DR ranking (most useful first)

| # | Service | What's free | Card | Headless | Stage | Verdict |
|---|---|---|---|---|---|---|
| 0 | **Kaggle** (have it) | 30 GPU-h/wk (P100 or 2×T4, 29 GB RAM); **TPU v3-8 VM = 96 CPU cores + 330 GB RAM**; 200 GB private datasets | No | **Yes** (Kaggle API) | Q/E/S | Keep as the backbone. The TPU-VM's 330 GB of RAM can hold the full BF16 model for CPU-side work |
| 1 | **AMD Developer Cloud** (AMD AI Developer Program) | **$100 credit ≈ 50 h of 1× MI300X (192 GB VRAM, 240 GB RAM, 5 TB NVMe)**, expires 30 days after deposit | No card stated | Likely (DigitalOcean droplet + SSH/API) | **Q + E (whole pipeline)** | **Best single option**: BF16 fits on one GPU. ROCm, not CUDA |
| 2 | **Nebius AI Builder Program** | $25 AI Cloud credit (≈ an H100 for up to a day at Spot); EU compute-grant track | **No** | Yes (Nebius CLI/API) | Q/E | Strong #2; user is in Ireland, so the EU grants apply |
| 3 | **Hugging Face Hub** repos/buckets | 100 GB private storage (free user); public storage best-effort; files < 200 GB recommended | No | **Yes** (HF token) | **S** | Default home for the 29 GB quant + eval results |
| 4 | **Modal** Starter | **$30/month** compute credit, renews monthly; 1 TiB Volumes free; 10 GPU concurrency | **Yes (required)** | **Yes (best-in-class API)** | Q/E | Great if a card is acceptable; set a $30 workspace budget |
| 5 | **Oracle Cloud Always Free** | A1 Arm **2 OCPU / 12 GB** (halved from 4/24 in June 2026), 200 GB block, 20 GB object, 10 TB/mo egress | Yes (identity check only) | **Yes** (OCI CLI/API) | P/S | Always-on ARM64 box to build and test the Rust engine; staging disk |
| 6 | **Lightning AI** Free | 1 free CPU Studio (4 CPU per docs / 16 GB per pricing page), runs 24/7 but restarts every 4 h; 10 GB free storage (50 GB cap) | No (phone needed) | Yes (Lightning SDK) *(verify)* | dev box | A better scratch box than the 7 GB sandbox; no free GPU any more |
| 7 | **Backblaze B2** | 10 GB storage, free egress up to 3× stored, free API calls | **No** | Yes (S3 API) | S | Small artifacts: calibration sets, logs, tokenizer |
| 8 | **Cloudflare R2** | 10 GB-month, 1M writes, 10M reads, zero egress | **Yes** (to enable R2) | Yes (S3 API) | S | Same role as B2; egress is always free |
| 9 | **Google Drive** | 15 GB shared with Gmail/Photos; files up to 5 TB | No | Partly (Drive API / Colab mount) | S | Too small for the quant unless split |
| 10 | **Google Cloud Free Trial** | $300 for 90 days; **no GPUs on a trial account**, no quota increases | Yes | Yes (gcloud) | E (CPU) | Fallback: a high-mem CPU VM for CPU eval of the 3B-active MoE |
| 11 | **Google TPU Research Cloud** | Free Cloud TPU quota by application (open to individuals); other GCP costs are paid | Yes (billing-enabled project) | Yes | Q/E (JAX/XLA) | Apply in parallel; slow and uncertain, and needs an XLA port |
| 12 | **Azure free account** | $200 for 30 days; **trials start at 0 GPU quota**, not eligible for increases | Yes | Yes (az CLI) | E (CPU) | CPU-only fallback, short window |
| 13 | **AWS Free plan** | $100 + up to $100 earned, 6 months; GPU instances not on the free plan | Reported "most no card" since Oct 2026 *(3rd-party)* | Yes | E (CPU) | CPU-only fallback |
| 14 | **Google Colab** (free) | GPU "heavily restricted", ≤ 12 h sessions, limits unpublished | No | **No**: SSH/remote control disallowed on free | manual only | Only for a human clicking; ToS risk if agent-driven |
| 15 | **HF ZeroGPU** | 5 min/day GPU (half or full RTX Pro 6000, 48/96 GB); host up to 2 Spaces (account ≥ 30 days old) | No | Via Gradio API only | demo | Demo of the finished model; not for batch eval |
| 16 | **ModelScope Notebook** | A10 24 GB for 36 h (cn docs) / "100 h" (intl quickstart); CPU 8c/32 GB unlimited; 100 GB storage | No | No (notebook) | — | Needs a **real-name Mainland Alibaba Cloud** account *(3rd-party reports)*. Likely unusable from Ireland |
| 17 | **Eval tooling**: EleutherAI lm-evaluation-harness + HF Community Evals (`.eval_results/`) | Free and open-source | — | Yes | E / publish | Run locally; publish scores in the model repo |

**Dead or not worth it (don't suggest):** SageMaker Studio Lab (closed to new customers), Saturn Cloud free compute (Free plan no longer includes resource use), Paperspace Gradient (legacy; DigitalOcean steers new users away, Gradient API deprecated, free tier is an 8 GB M4000 with 5 GB storage), Deepnote (free = 2 vCPU/5 GB, no GPU), Intel Tiber AI Cloud (free learning notebooks only; instances need credits/coupon), HF free CPU Spaces (Gradio/Docker Spaces now need PRO), Lightning free GPU credits (removed Dec 2026), Open LLM Leaderboard (retired 13 Mar 2025), Colab Pro for Education (no new sign-ups), Oracle "4 OCPU/24 GB" (now 2/12), AWS 12-month free tier (replaced July 2025). GitHub Actions is excluded at the user's request.

---

## Recommended plan

1. **Apply today** for AMD AI Developer Program credits (approval takes 2–3 business days, up to a week at busy times) and join the Nebius Builder Program (instant, no card).
2. **AMD MI300X (about 50 h):**
   - Download BF16 from HF.
   - Run GPTQ on one GPU (GPTQModel/AutoRound support ROCm; verify MoE support for Qwen4).
   - Run lm-eval log-likelihood for BF16 and the quant back to back.
   - Push the quant to HF.
   - **Destroy the VM when done**: a powered-off VM still burns credit.
3. **Nebius H100 ($25):** backup or re-run for the eval of the quant (29 GB fits easily; 70 GB BF16 fits on 80 GB, tightly).
4. **Kaggle:**
   - Repeat the eval on the quant using 2×T4 (32 GB VRAM total), or CPU on the TPU-VM (330 GB RAM).
   - Keep the weights as a private Kaggle Dataset/Model (200 GB private quota) so notebooks mount them with no download.
5. **Storage:** the HF private repo is canonical. B2/R2 hold small artifacts.
6. **Rust phone engine:** an Oracle A1 (ARM64 Neoverse) box for aarch64 builds, NEON correctness tests and long-running jobs.

---

## Per-service detail

### 0. Kaggle (already have; new account is age-gated)
- **Gives:**
  - 30 GPU h/week, "sometimes higher". Source: https://www.kaggle.com/docs/efficient-gpu-usage
  - Per session: 12 h (TPU 9 h), 20 GB saved `/kaggle/working` plus scratch disk.
  - P100 or T4×2 machines: 4 CPU and 29 GB RAM.
  - **TPU 1VM: 96 CPU cores and 330 GB RAM** (from the notebook spec). TPU quota is separate.
  - Datasets: 200 GB per dataset and 200 GB of private datasets in total.
  - Sources: https://www.kaggle.com/docs/notebooks · https://www.kaggle.com/docs/datasets
- **Headless:** yes. The docs recommend the Kaggle API (`kaggle kernels push`). There is also an experimental "Kaggle Jupyter Server" you can attach VS Code or Colab to.
- **Terms:** ML use is the intended purpose. One account per person.
- **How it helps:**
  - Calibration and eval of the quant on 2×T4 (32 GB VRAM total, at the limit for 29 GB plus KV cache; may need CPU offload).
  - CPU-RAM-heavy steps (BF16 load, layer-wise GPTQ orchestration, CPU log-likelihood) on the TPU-VM host.
  - Private dataset storage for the weights.

### 1. AMD Developer Cloud: complimentary credit
- **Gives:**
  - AI Developer Program members get **$100** credit, expiring 30 days after deposit.
  - Small config: **1× MI300X 192 GB VRAM, 20 vCPU, 240 GB RAM, 720 GB boot NVMe, 5 TB scratch NVMe**.
  - About $1.99/h, so roughly 50 h. AMD's own article says "approximately 50 hours".
  - Sources: https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html · https://www.amd.com/en/developer/resources/technical-articles/2026/openclaw-with-vllm-running-for-free-on-amd-developer-cloud-.html · https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html
- **Card:** the FAQ treats a payment method as optional: with none on file, the VM is destroyed when credit runs out; with one on file, it auto-charges. **Do not add a card** if charges must never happen.
- **Headless:** runs on DigitalOcean GPU Droplets. SSH, plus the DO API/`doctl` *(unverified that AMD-credit accounts get API tokens; at minimum, SSH works once a droplet exists)*.
- **Terms:**
  - Intended for "independent developers and open-source project contributors involved with ML". Allocation is based on the stated use case.
  - Restrictions cover third-party resale, export-control abuse and patent analysis. Nothing against ML eval.
  - One program account.
- **User must do:**
  - Create an AMD account and join the AI Developer Program.
  - Member Perks → Request Cloud Credits, with affiliation, intended use and a public profile (GitHub/LinkedIn).
  - Activate the credit link, then add our SSH key.
- **Helps:** everything. BF16 fits in VRAM, the quant builds on one GPU, and both evals run fast.
- **Caveats:** ROCm stack; check GPTQModel/vLLM ROCm support for Qwen4 MoE. Credit covers the GPU only (volumes, snapshots and object storage are not covered). Powered-off VMs still bill.

### 2. Nebius AI Builder Program
- **Gives:**
  - $25 Nebius AI Cloud credit ("a B300 for an afternoon or an H100 for up to a day at Spot prices").
  - Plus $25 Token Factory credit and other partner credits.
  - **No credit card required.**
  - Compute grants are available for European builders advancing open source.
  - Sources: https://dev.nebius.com/builders · https://dev.nebius.com/builders-compute-grants
- **Headless:** Nebius AI Cloud has CLI/API (https://docs.nebius.com/) *(token flow not tested)*.
- **Terms:** "primarily intended for learning, testing, and experimentation". This project fits.
- **User must do:** sign up, verify email, claim credits. Optionally apply for an EU compute grant (GitHub repo + plan).
- **Helps:** eval of the quant and BF16 on an H100 80 GB; GPTQ build. Spot capacity can be interrupted, so checkpoint work.

### 3. Hugging Face Hub (storage)
- **Gives:**
  - Free user/org: **100 GB private**, public storage "best-effort" (abuse mitigations; keep uploads useful).
  - Recommended file size under 200 GB (500 GB hard limit); under 100k files per repo.
  - Storage Buckets (S3-compatible) count against the same quota.
  - Source: https://huggingface.co/docs/hub/storage-limits
- **Headless:** yes (`hf upload`, `huggingface_hub`, write token).
- **Terms:** designed for model weights. Fine for a personal quant; check the base model's license allows redistribution if made public.
- **User must do:** create a fine-grained write token.
- **Helps:** canonical storage/transfer of the 29 GB quant; every compute provider downloads from it fast.
- **Also:** HF Jobs and Spaces hardware are pay-per-use (Jobs need a positive credit balance), so they are not free. Sources: https://huggingface.co/docs/hub/jobs-pricing · https://huggingface.co/docs/hub/spaces-overview

### 4. Modal (Starter)
- **Gives:**
  - $0 plan with **$30/month included compute**. Per-second GPU pricing: T4 $0.000150/s, L40S $0.000553/s (≈ $1.99/h → ~15 h/mo), A100-80GB $0.000747/s (≈ $2.69/h → ~11 h/mo), H100 $0.001192/s (≈ $4.29/h → ~7 h/mo).
  - 1 TiB Volumes included; 10 GPU concurrency.
  - Model APIs are billed per token from the first request and are **not** covered.
  - Source: https://modal.com/pricing
- **Card:** **required**. "you must have a payment method on file in order to use Modal". Source: https://modal.com/docs/guide/billing
  - Set a workspace budget (https://modal.com/docs/guide/budgets) at $30 so overage can't happen.
- **Headless:** yes. `modal token` plus Python SDK; ideal for agent-launched jobs.
- **Terms:** ML inference, training and batch are the core use.
- **Helps:** eval runs (the quant on an L40S; BF16 on an A100-80 or 2×L40S); GPTQ build on an A100-80 with a Volume holding the weights.

### 5. Oracle Cloud Always Free
- **Gives:**
  - Arm A1 Flex: 1,500 OCPU-h + 9,000 GB-h per month = **2 OCPU / 12 GB** for Always Free tenancies.
  - 2× AMD micro (1 GB).
  - **200 GB block**, 20 GB object, **10 TB/month egress**.
  - Idle instances can be reclaimed (p95 CPU < 20% over 7 days, etc.).
  - Also a $300 / 30-day trial.
  - Sources: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm · https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier.htm
- **Card:** yes, for identity only. No virtual, prepaid or PIN debit cards. Not charged unless upgraded. Source: https://www.oracle.com/cloud/free/faq
- **Headless:** yes (OCI API keys / CLI / Terraform).
- **Terms:** general-purpose VM use is allowed. Crypto mining is not; keep the box doing real work to avoid idle reclamation.
- **User must do:**
  - Sign up with a card and phone.
  - Pick a home region carefully (A1 capacity is often "out of host capacity").
  - Create an API key for us.
- **Helps:**
  - **ARM64 (aarch64) build and test host for the Rust phone engine**, closer to the Poco F6's cores than x86.
  - Always-on orchestrator and staging disk (the 29 GB quant fits on 200 GB block).
  - 12 GB RAM can't hold the model in memory.

### 6. Lightning AI (Free)
- **Gives:**
  - One free CPU Studio at a time, running 24/7 but restarting every 4 h. The pricing page lists it as 16 GB; the billing docs call it a "4-CPU Studio".
  - 10 GB free storage (50 GB persistent cap).
  - Up to 2 concurrent GPUs, **paid** (T4 $0.55/h).
  - The pricing page marks free credits "Not included" on Free, but the sign-up page still advertises "80 free GPU hours". **Treat free GPU as gone** (third-party trackers logged the removal around 11 Dec 2026).
  - No card; a real (non-VoIP) phone number is required.
  - Sources: https://lightning.ai/pricing · https://lightning.ai/docs/platform/overview/faq/billing · https://lightning.ai/docs/platform/overview/faq
- **Headless:** Lightning SDK can start Studios and run commands with an API key *(verify on the free tier)*.
- **Terms:** one account; ML dev is the intended use.
- **Helps:** a persistent-ish dev/orchestration box with more RAM than the 7 GB sandbox. Not enough for the model itself.

### 7. Backblaze B2
- **Gives:**
  - First 10 GB always free, then $6.95/TB/month.
  - Free egress up to 3× the average stored amount.
  - Free Class A/B/C API calls (Class D: 2,500/day free).
  - Source: https://www.backblaze.com/cloud-storage/pricing
- **Card:** **no**. The sign-up page says "No credit card required" (https://www.backblaze.com/b2/sign-up.html). Public buckets reportedly need payment history *(3rd-party)*.
- **Headless:** yes (S3-compatible keys).
- **Helps:** small artifacts (eval JSONs, calibration tokens, logs). 10 GB can't hold the quant.

### 8. Cloudflare R2
- **Gives:**
  - 10 GB-month Standard storage, 1M Class A and 10M Class B operations per month, free egress.
  - Storage list price rises to $0.0185/GB-month for new subscriptions from 1 Jan 2027.
  - Source: https://developers.cloudflare.com/r2/pricing/
- **Card:** **yes**. Enabling R2 requires a payment method, even for free-tier use. Sources: https://developers.cloudflare.com/billing/get-started/create-billing-profile · community confirmation https://community.cloudflare.com/t/r2-free-tier-is-a-payment-method-required-on-the-free-plan/987997
- **Headless:** yes (S3 API tokens).
- **Helps:** same as B2; no charge when many providers pull the same file.

### 9. Google Drive
- **Gives:** 15 GB shared across Drive, Gmail and Photos; single files up to 5 TB; 750 GB/day upload. Sources: https://support.google.com/drive/answer/2375123 · https://knowledge.workspace.google.com/admin/drive/storage-and-upload-limits-for-google-workspace
- **Card:** no. **Headless:** Drive API (OAuth) or Colab mount.
- **Helps:** small artifacts only.

### 10. Google Cloud Free Trial
- **Gives:**
  - $300 over 90 days.
  - On a Free Trial billing account you **can't add GPUs** or request quota increases.
  - Free-tier e2-micro.
  - Source: https://cloud.google.com/free/docs/free-cloud-features
- **Card:** yes, required at sign-up. Not charged unless you upgrade.
- **Headless:** yes (gcloud/service account).
- **Terms:** no crypto mining; one trial per customer.
- **Helps:** CPU-only eval of the quant on a high-mem VM, within default quotas *(quota sizes not checked)*. Upgrading unlocks GPUs but ends "no charges", so **don't upgrade**.

### 11. Google TPU Research Cloud (TRC)
- **Gives:**
  - Free Cloud TPU quota for accepted applicants, on a rolling basis.
  - "open to researchers worldwide… No university affiliation… required".
  - Expected to share the results publicly.
  - Storage/network are **not** free; needs a billing-enabled GCP project.
  - Sources: https://sites.research.google/trc/about/ · https://sites.research.google/trc/faq/
- **Card:** yes (billing project). **Headless:** yes (gcloud TPU VMs).
- **Helps:** only if we port to JAX or PyTorch/XLA. Slow path; low priority.

### 12. Azure free account
- **Gives:** $200 within 30 days, plus 12-month free small services. **Free trials aren't eligible for quota increases; GPU SKUs start at 0 quota.** Sources: https://azure.microsoft.com/en-us/pricing/purchase-options/azure-account · https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/azure-subscription-service-limits
- **Card:** yes ($1 temporary authorization hold). **Headless:** yes.
- **Helps:** a CPU box for a few weeks at most. Low value.

### 13. AWS Free plan
- **Gives:** $100 at sign-up plus up to $100 from activities. The Free plan ends after 6 months or when the credits run out. It covers select services; GPU instances are not among the free-plan services *(3rd-party reading)*. Sources: https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html · https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html
- **Card:** historically required; reportedly not needed for most sign-ups since Oct 2026 *(3rd-party: https://startupscredits.com/guides/aws-free-tier)*.
- **Helps:** a CPU box. Low value.

### 14. Google Colab (free)
- **Gives:** free GPUs/TPUs, "heavily restricted". Limits aren't published; at most 12 h per session.
- **Terms (key):**
  - On the free tier, "remote control such as SSH shells", "bypassing the notebook UI", and "using multiple accounts" are disallowed.
  - Colab prioritizes users "actively programming in a notebook".
  - **Agent-driven or headless use is a ToS risk, so don't automate it.**
  - Source: https://research.google.com/colaboratory/faq.html
- **Card:** no. **Headless:** no.
- **Helps:** a human could manually run a small eval on a T4. 29 GB doesn't fit a single T4 anyway.

### 15. Hugging Face ZeroGPU
- **Gives:**
  - Half RTX Pro 6000 (48 GB) by default, or a full one (96 GB, 2× quota).
  - **Free account: 5 min/day** of GPU.
  - Hosting: up to 2 ZeroGPU Spaces for accounts at least 30 days old; Gradio only.
  - Source: https://huggingface.co/docs/hub/spaces-zerogpu
- Community GPU grants can be requested per Space (https://huggingface.co/docs/hub/spaces-overview). They are meant for demos.
- **Helps:** a public demo of the finished quant only.

### 16. ModelScope Notebook
- **Gives:**
  - New users: GPU 8 cores / 32 GB RAM / 24 GB VRAM (A10) for 36 h; CPU 8c/32 GB long-term; persistent `/mnt/workspace`. Source: https://modelscope.cn/docs/notebook/intro
  - The international quickstart says "100 hours of free GPU". Source: http://www.modelscope.ai/docs/intro/quickstart
- **Catch:** requires binding an Alibaba Cloud account. Several reports say it must be a real-name **Mainland China** account; an open GitHub issue reports that some countries are missing from the Alibaba Cloud registration form *(3rd-party: https://github.com/modelscope/modelscope/issues/1915)*.
- 24 GB VRAM is under 29 GB anyway. **Not recommended.**

### 17. Eval tooling
- The Open LLM Leaderboard is **retired** (announced 13 Mar 2025). Source: https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard/discussions/1135
- Its benchmarks still run locally via EleutherAI lm-evaluation-harness (free, open-source).
- HF "Community Evals": store scores as `.eval_results/*.yaml` in the model repo, and they show on the model page and on benchmark leaderboards. Sources: https://huggingface.co/docs/hub/eval-results · https://huggingface.co/blog/community-evals

### Grants an individual can apply to (not re-verified on their own pages; excerpts seen via search)
- Nebius EU compute grants (above).
- Inference.net grants, up to $10k for open-source AI, rolling: https://inference.net/grants
- CloudRift AI Grant, $100–$1,000 GPU credits: https://www.cloudrift.ai/ai-grant
- fal research grants (open source, "no formal degree required"): https://fal.ai/grants
- HF community GPU grant for a Space (demo hosting).
- NVIDIA Academic Grant: **not accepting applications** and faculty-only *(3rd-party: https://dev.to/saifuddin/the-compute-grants-exist-most-of-them-were-written-for-someone-with-a-university-badge-1bla)*.

---

## Open questions / not verified
- Whether the AMD Dev Cloud credit account can issue DigitalOcean API tokens (for fully headless launch) and whether it truly needs no card. The FAQ implies it doesn't.
- GPTQ support for the Qwen4 MoE architecture on ROCm (GPTQModel/AutoRound): test before spending AMD hours.
- Lightning AI: conflicting "80 free GPU hours" (sign-up page) vs "free credits Not included" (pricing page).
- GCP trial default CPU/RAM quotas (which VM sizes are allowed without an increase).
- Saturn Cloud: the old blog posts claim 150 free hours/month, but the current plan page says the Free plan must upgrade to Pro for resource use. Treated as dead.
