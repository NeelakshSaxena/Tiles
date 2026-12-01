# Compute feasibility report

Status: Phase 0 estimate, 2026-12-02. **Every number here is an estimate with stated
assumptions, not a measurement.** Phase 1 replaces the local-throughput assumption with a
measured value; until then treat time estimates as ranges good to roughly ±2×.

## 0. Measured on this laptop (Phase 1, 2026-12-02)

From `scripts/bench_gpu.py` (raw output `logs/bench_gpu.json`), torch 2.14.1+cu130, native Windows:

| Measurement | Result |
|---|---|
| bf16 matmul, 8192², 20 s sustained | **30.5 TFLOPS** (top of the 20–30 estimate below; short run, thermals over hours still unmeasured) |
| Qwen2.5-0.5B generation, HF `generate`, batch 1, bf16 | 11.8 tokens/s (Python overhead dominates; batched eval and llama.cpp will be much faster) |
| One full-parameter AdamW step, Qwen2.5-0.5B, seq 1024, batch 1 | fits, peak 4.0 GiB, 1.0 s |
| Same, batch 4 (+ activation checkpointing), seq 1024 / 2048 | **out of memory**: the logits tensor alone is batch × seq × 151,936 vocab × 4 B ≈ 2.3–4.6 GiB |

Consequence: full fine-tuning of the 0.5B base locally is feasible but needs a chunked/fused
cross-entropy (never materialise full fp32 logits) and 8-bit optimizer states for comfortable
batch sizes. The effective-throughput assumption below (5–12 TFLOPS) stays as is until a real
training run measures MFU.

## 1. Method and assumptions

**Training compute.** For a dense decoder-only Transformer, training cost is approximately
`C ≈ 6 · N · D` FLOPs (N = parameters, D = training tokens), the standard approximation from
Kaplan et al. 2020 (arXiv:2001.08361) and Hoffmann et al. 2022 (arXiv:2203.15556). It ignores
attention's sequence-length term, which adds roughly 5–15% at 2k context for these sizes.

**Token budgets.** Two reference points per model size:

- *Chinchilla-optimal*: D ≈ 20 · N (Hoffmann et al. 2022). Compute-optimal for a fixed training
  budget, but not inference-optimal.
- *Over-trained*: small models that people actually use are trained far past this because they
  are cheap at inference (Sardana et al. 2023, arXiv:2401.00448). Reference: SmolLM2-1.7B was
  trained on ~11T tokens, ~1e23 FLOPs, reported as ~$250k of GPU compute (arXiv:2502.02737).
  TinyLlama-1.1B was trained on 3T tokens.

**Throughput.** Measured anchor: TinyLlama reports 24k tokens/s per A100-40GB for a 1.1B model
(56% MFU) and 3,456 A100-hours per 300B tokens (arXiv:2401.02385, repo jzhang38/TinyLlama).
Check: `6 × 1.1e9 × 3e11 / (24,000 × 6 × 1.1e9 tok·FLOP/s)` ≈ 3,470 h, consistent. So
**~150 TFLOPS effective per A100** is used below.

**Local GPU (RTX 4060 Laptop, 8 GB, 100 W cap).** Peak dense bf16 tensor throughput is
**not measured**. Estimate: ~20–30 TFLOPS peak, obtained by scaling NVIDIA's published Ada
RTX 4090 tensor figures by SM count (24 vs 128) and clock, then discounting for the laptop
power cap. With a realistic 30–50% MFU for small models on a laptop, the working assumption is
**5–12 TFLOPS effective, central value 8**. Phase 1 must measure this.

**Training memory per parameter** (weights + gradients + optimizer state; activations extra):

| Recipe | Bytes/param | Notes |
|---|---|---|
| AdamW, bf16 compute, fp32 master weights + fp32 grads (standard mixed precision) | 16 | ZeRO paper accounting (arXiv:1910.02054) |
| AdamW, bf16 weights and grads, fp32 m and v, no master copy | 12 | Some stability risk without stochastic rounding |
| 8-bit AdamW (Dettmers et al. 2021, arXiv:2110.02861), bf16 weights/grads | ~6 | Needs bitsandbytes; Windows support must be checked |

Plus: CUDA context (~0.5–1 GB), activations, and **logits**. For small models, logits are a
hidden trap: 16k tokens/step × 32k vocab × 4 bytes (fp32) ≈ 2.1 GB. The loss must be computed in
chunks. Activation checkpointing (Chen et al. 2016, arXiv:1604.06174) trades ~30% more compute
for much less activation memory.

## 2. Per-size estimates

Parameter counts include embeddings. "Local time" uses 5 / 8 / 12 TFLOPS effective and assumes
the laptop can run 24/7, which is itself unverified (thermals, interruptions).

### 2.1 Compute and time

| Size | Chinchilla tokens | FLOPs (6ND) | Local time (5–12 TF) | A100-hours @150 TF | Over-trained example | A100-hours |
|---|---|---|---|---|---|---|
| 100M | 2B | 1.2e18 | **28–67 h** | ~2 | 100B tok: 6e19 | ~110 |
| 300M | 6B | 1.1e19 | **10–25 days** | ~20 | 300B tok: 5.4e20 | ~1,000 |
| 500M | 10B | 3.0e19 | 29–69 days | ~56 | 500B tok: 1.5e21 | ~2,800 |
| 1.2B | 24B | 1.7e20 | 167–400 days | ~320 | 1T tok: 7.2e21 | ~13,000 |
| 1.5B | 30B | 2.7e20 | 260–625 days | ~500 | 1T tok: 9.0e21 | ~17,000 |
| 1.8B | 36B | 3.9e20 | 375–900 days | ~720 | 1T tok: 1.1e22 | ~20,000 |

Reference: SmolLM2-1.7B at 11T tokens ≈ 1.1e23 FLOPs ≈ 200,000 A100-hours equivalent.

### 2.2 Memory (weights + grads + optimizer only)

| Size | 16 B/param | 12 B/param | 6 B/param (8-bit Adam) | Fits 8 GB locally for training? |
|---|---|---|---|---|
| 100M | 1.6 GB | 1.2 GB | 0.6 GB | Yes, comfortably |
| 300M | 4.8 GB | 3.6 GB | 1.8 GB | Yes, with activation checkpointing and chunked loss |
| 500M | 8.0 GB | 6.0 GB | 3.0 GB | Only with 12 or 6 B/param recipes; tight |
| 1.2B | 19 GB | 14 GB | 7.2 GB | No (6 B/param leaves no room for activations) |
| 1.5B | 24 GB | 18 GB | 9 GB | No |
| 1.8B | 29 GB | 22 GB | 11 GB | No |

CPU offload is not an escape hatch: 15.4 GB system RAM cannot hold 1.2B+ optimizer state.
**Full-parameter fine-tuning (SFT) of our own 1B+ model also cannot be done locally**, and LoRA
is ruled out as the primary strategy, so post-training at target scale also needs external
compute.

### 2.3 Storage

| Item | Size rule | Examples |
|---|---|---|
| Tokenized data | 2 bytes/token (uint16 ids, vocab < 65,536) | 2B tok = 4 GB, 36B tok = 72 GB, 300B tok = 600 GB |
| Raw text | ~4 bytes/token (English, varies) | 36B tok ≈ 150 GB raw |
| Full training checkpoint | ~16 bytes/param (resume state) | 300M = 4.8 GB, 1.8B = 29 GB |
| Inference weights | 2 B/param bf16, ~0.6 B/param at ~4.5-bit | 1.8B = 3.6 GB bf16, ~1.1 GB 4-bit |

G: has ~281 GB free. That supports Chinchilla-scale datasets up to ~1.8B (tokenized) plus a few
checkpoints, but not over-trained corpora (hundreds of GB to TB), which must be streamed or
stored with the external compute provider.

### 2.4 Inference against the 8 GB deployment target

| Size | bf16 weights | int8 | ~4.5-bit (e.g. GGUF Q4_K_M) |
|---|---|---|---|
| 1.2B | 2.4 GB | 1.2 GB | ~0.7 GB |
| 1.8B | 3.6 GB | 1.8 GB | ~1.0 GB |

KV cache per token = 2 × layers × kv_heads × head_dim × bytes. Example 1.5B-class config with 28
layers, head_dim 128, bf16:

- full multi-head attention, 16 KV heads: 229 KB/token → 32k context ≈ 7.5 GB (does not fit beside weights)
- GQA with 4 KV heads: 57 KB/token → 32k context ≈ 1.9 GB

**Conclusion: any 1–2B dense model fits the 8 GB inference target easily; GQA (or similar KV
reduction) is what keeps long context inside it.** Mobile (6–12 GB shared DRAM; MobileLLM,
arXiv:2402.14905, argues an app should use a small fraction of it) points to ~4-bit weights and
modest context.

## 3. Mixed precision, accumulation, checkpointing, distribution

- **Mixed precision:** bf16 autocast on the 4060 (compute capability 8.9). fp16 with loss scaling
  (Micikevicius et al. 2017, arXiv:1710.03740) only where bf16 is unavailable (e.g. Kaggle T4).
- **Gradient accumulation:** effective batch for small LMs is typically 0.5M–2M tokens/step.
  Locally a micro-batch of ~8–16k tokens means 32–128 accumulation steps; that is fine, it just
  means few optimizer steps per hour.
- **Checkpointing:** two kinds. Activation checkpointing (memory) and resume checkpoints (time).
  Resume checkpoints every ~30–60 min are mandatory on a laptop and on free tiers with 9–12 h
  session limits. `tiles.run.write_checkpoint_metadata` already defines their metadata sidecar.
- **Distributed training:** not needed locally (one GPU). Needed for external multi-GPU/TPU runs:
  PyTorch DDP/FSDP on GPUs, or JAX / torch_xla on TPUs. A TPU path means a second code path; this
  cost must be weighed before committing (Phase 5).

## 4. Compute availability (what exists, as far as verified)

| Source | What it offers | Status | Effective FLOPs/week (estimate) |
|---|---|---|---|
| Local RTX 4060 Laptop | 1 GPU, 8 GB, 24/7 if thermals allow | Owned, free | ~3–7e18 |
| Kaggle notebooks, GPU | ~30 h/week, T4×2 (fp16 only, no bf16), 12 h sessions | Free; quota from Kaggle docs and third-party 2026 guides, not verified on the account | ~2–4e18 (T4s are slow) |
| Kaggle notebooks, TPU | ~20 h/week, TPU v5e-8 reported by a third-party 2026 guide | Free; needs JAX or torch_xla; **unverified** | ~4–6e19 if ~35–50% MFU is reached |
| Google TPU Research Cloud | Free TPU quota by application for researchers | Requires application and approval; **unverified** | Unknown |
| Google Colab free | T4, unpredictable session limits | Free, unreliable for long runs | Small |
| Paid cloud GPUs | A100/H100 by the hour | **Not assumed** (constraint 9). Prices change often; get a live quote before any decision | n/a |

Interesting result: running the local laptop around the clock yields about as much as Kaggle's
free GPU tier. The only free source that moves the needle by an order of magnitude is TPU time,
and it comes with a porting cost and session limits.

## 5. Classification

### Possible on local hardware
- Tokenizer training on samples up to a few GB of text (CPU).
- Data pipeline: download (after approval), dedup, filtering, tokenization, manifests.
- Models from ~10M to ~100M at Chinchilla-optimal budgets (hours to ~3 days each).
- Architecture and hyper-parameter ablations at 10–150M (the main research engine).
- Small scaling-law fits (several sizes ≤150M) to predict larger runs.
- A single 300M Chinchilla run (10–25 days), or 300M runs at reduced token budgets.
- SFT / post-training experiments on our own ≤300M models.
- Evaluation of any model ≤8B at 4-bit (teachers, baselines) and of our own checkpoints.
- Quantization and llama.cpp / ExecuTorch export experiments.

### Requires external compute
- 500M at Chinchilla in reasonable time; anything 1.2B–1.8B at all.
- Full-parameter post-training of the final 1.2B–1.8B model.
- Any over-trained run (≥100B tokens) at ≥300M.

### Potentially possible with free compute (unverified)
- 300M–500M Chinchilla runs on Kaggle TPU v5e-8 (days to ~1 week of quota each).
- 1.2B–1.8B at roughly Chinchilla budgets (24–36B tokens) over ~1–2 months of Kaggle TPU quota,
  *if* the TPU stack works, MFU is reasonable, and resumption across 9–12 h sessions is robust.
- More if a TPU Research Cloud application is approved.

### Currently infeasible
- Matching the training budgets of current 2B-class models (≥1e22–1e23 FLOPs; trillions of tokens).
- Therefore, **beating most 2B-class models across broad benchmarks is not realistic on the
  current budget.** Credible targets are narrower: chosen tasks (e.g. tool calling, specific
  reasoning formats) where data quality, curriculum and distillation-style data can substitute
  for raw compute, compared at equal or lower training compute.

## 6. Cost

With only owned hardware and free tiers the cash cost is the electricity for the laptop (100 W
GPU cap; a 30-day run ≈ 72–100 kWh including the rest of the system, a rough figure). If paid
compute is ever considered, cost = A100-hours from table 2.1 × a live quote. Example arithmetic
only: the 1.5B Chinchilla run is ~500 A100-hours; a 1T-token 1.5B run is ~17,000 A100-hours.
No paid service is used without explicit approval.

## 7. What must be measured next (Phase 1)

1. Sustained bf16 matmul TFLOPS and actual tokens/s for 10M / 50M / 100M models on the 4060.
2. Peak VRAM per micro-batch size, with and without activation checkpointing.
3. Thermal throttling over a ≥2 h run.
4. Native Windows vs WSL2 throughput (torch.compile availability).
5. Kaggle account quotas (GPU/TPU hours actually granted).
