# Phases 2–4 report (~0.5B): merging, fine-tuning, quantisation

> **Update (same day, after C: was cleaned):** fine-tune v2 ran locally and is the new best model:
> test GSM8K **46.0** / BFCL **79.0** / ARC **33.7** vs Instruct 43.7 / 45.7 / 32.0, 8-bit lossless.
> Details: `docs/experiments/2026-12-02_sft-v2-and-interpolation.md`. The sections below are the
> state before that run.

Date: 2026-12-02 · Harness v0 · all numbers from `experiments/*/results.json` (run ids in the
experiment notes). Test split = 300 questions per task, run once per reported candidate.
Standard error at n=300 is about ±2.6–2.9 points.

## Headline (test split)

| Model | GSM8K | BFCL simple | ARC-C acc_norm | Size |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct (starting point) | **43.7** | 45.7 | 32.0 | 0.99 GB bf16 |
| **Tiles-0.5B-expo** = base + 1.2·(Instruct − base) | 37.7 | **65.3** | 31.7 | 0.99 GB bf16 |
| Tiles-0.5B-expo, 8-bit (Q8_0, simulated) | 38.3 | 67.7 | 31.7 | ~0.53 GB |
| Tiles-0.5B-expo, 4-bit (Q4_0, simulated) | 22.0 | 45.0 | 31.0 | ~0.28 GB |
| Instruct, 4-bit (Q4_0, simulated) | 20.7 | 32.3 | 32.7 | ~0.28 GB |

- The free extrapolation merge gives **+19.6 points on tool calling** but **−6.0 on GSM8K** (both
  beyond the standard error). It is a trade-off, not a free lunch. Pre-registration rule 4 ("beat
  every ingredient") is **not** met, because math regresses.
- 8-bit costs nothing measurable. Plain 4-bit round-to-nearest including the embedding loses
  15–20 points at this size. If 4-bit is needed, use llama.cpp K-quants with the embedding/output
  layer kept at 6–8 bits and measure again; 8-bit (0.53 GB) already fits phones easily.

## What was tried

| Phase | Experiment | Outcome | Notes |
|---|---|---|---|
| 2 | 10 merges of Instruct with Coder/Coder-Instruct (linear, SLERP, TA, TIES, DARE) | all collapse | Coder is 46% (L2) from base vs Instruct 4%: different basin (D-019) |
| 2 | Extrapolation λ = 1.2 / 1.5 | λ = 1.2 best | confirmed on test above |
| 3 | Full fine-tunes on GSM8K-train / tools / mix (lr 1e-3) | BFCL up to 71% dev, GSM8K down 22–48 points | human GSM8K solutions are worse than the model's own CoT; forgetting |
| 2+3 | Fine-tune-then-merge (tool task vector into expo) | GSM8K 2% | tool fine-tune vector too destructive |
| 3 | Rejection-sampled own math solutions | 4,077 / 7,473 kept (55%) | `data/processed/sft/gsm8k_selfgen__...` |
| 3 | Fine-tune v2 (own math + tools, lr 3e-4) | **not run**: stopped by the C: guard | see blocker |

## Blocker: local fine-tuning vs. the C: drive

Starting a fine-tune needs ~7 GB of extra Windows commit (on WDDM, GPU memory counts against it).
With ~7.6 GB of headroom, Windows grows `C:\pagefile.sys`; C: went from 6.1 to 0.6 GB within
seconds and the guard (`scripts/guarded_queue.ps1`) killed the job. Evaluation and merging still
run safely. Fixes, owner's choice: move the pagefile to G: (Windows setting), or run fine-tunes on
RunPod (`docs/runpod/RUNPOD_SETUP.md`).

## Engineering added
- `src/tiles/merge.py`: 5 merge methods, GPU, chunked, crash-safe reads (tests incl. chunk equivalence)
- `src/tiles/sft.py` + `scripts/sft.py`: 8 GB full fine-tuning recipe (D-021)
- `src/tiles/quant.py`: simulated Q8_0/Q4_0; `run_eval.py --quant`
- `scripts/self_distill_math.py`, `task_vector_stats.py`, `summarize_results.py`, `guarded_queue.ps1`
- Tests: 56, all pass (`python -m unittest discover -s tests`)

## Recommended next step
Run fine-tune v2 (config `configs/sft/sft_v2_selfmath_tools.toml`, ~45 min) once the pagefile is
off C:, or on a small RunPod GPU. Its goal: keep Instruct's 43.7% GSM8K while reaching ≥ 60% BFCL.
If it works, merge it with the expo model and repeat the recipe at 1.5B on RunPod.
