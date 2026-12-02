# Extrapolation merges and first full fine-tunes (dev split)

- Date: 2026-12-02 · Harness v0 · dev split (n=100 per task), chat template unless noted
- Git: 4225768 (exploratory: run before that commit's final edits)
- Hardware: RTX 4060 Laptop 8 GB

## Extrapolation (Phase 2, round 2)

θ = base + λ·(Instruct − base), λ > 1 pushes Instruct further along its own fine-tuning direction.

| Model | GSM8K | BFCL | ARC acc_norm | Run |
|---|---|---|---|---|
| Instruct (λ = 1) | 49 | 41 | 27 | 20261202-043303 |
| **λ = 1.2** | **51** | **61** | 27 | 20261202-060714 |
| λ = 1.5 | 43 | 49 | 28 | 20261202-061239 |

λ = 1.2 is the best model so far on dev (+20 points on BFCL, +2 on GSM8K). With n = 100 the
standard error is about ±5 points, so the BFCL gain is clearly real and the GSM8K gain is within
noise. **Not yet confirmed on test** (the test run crashed on a Windows memory limit; see below).
Plain prompting of the same merge gives BFCL 0: these models need their chat template.

## Full fine-tunes of Instruct (Phase 3, round 1)

Recipe D-021 (all 358M transformer weights trained, embedding frozen, Adafactor lr 1e-3, 1 epoch,
batch 16 sequences, max 1,024 tokens). Training time and throughput from the run logs.

| Run | Data | Examples | Time | GSM8K | BFCL | ARC |
|---|---|---|---|---|---|---|
| sft_math | GSM8K train (human solutions) | 7,473 | 31 min | **27** (−22) | 51 | 29 |
| sft_tools | Hermes/Glaive single calls | 3,764 | 15 min | **1** (−48) | 60 | 24 |
| sft_mix | both | 11,237 | 46 min | 27 | **71** | 27 |

Findings:
1. Tool-call SFT works (BFCL 41 → 60–71), but partly through output-format alignment (D-020).
2. **Training on the terse human GSM8K solutions makes the model worse at GSM8K** (49 → 27). Its own
   chain-of-thought is longer and more careful than the human solutions it was taught to imitate.
   Tools-only training destroys math completely (1%): catastrophic forgetting at this learning rate.
3. Next: train math on the model's *own* verified solutions (rejection sampling,
   `scripts/self_distill_math.py`), lower the learning rate, and merge the tool fine-tune's task
   vector into the λ = 1.2 model (round 3, configs ready in `configs/merges_r3/`).

## Blocker hit

Round 3 evals and the λ = 1.2 test run crashed with CUDA out-of-memory while ~6 GB of VRAM was free:
on Windows (WDDM) GPU memory counts against the system commit limit, which was exhausted because
the swap file on C: could not grow further (C: at 0.2–0.6 GB). Paused until memory is freed.
