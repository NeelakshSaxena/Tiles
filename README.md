# Tiles

A small language model project on a student budget: take an openly licensed pretrained model and
make it better at specific skills using **cheap weight-space methods and full fine-tuning on one
8 GB laptop GPU**. No paid compute, no LoRA.

**Result so far: [Tiles-0.5B v2](https://huggingface.co/NeelakshSaxena/Tiles-0.5B-v2)**, a full
fine-tune of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
(Apache-2.0) made in 24 minutes. It is a derivative of that model, not one trained from scratch.

## Results

Held-out test split, 300 questions per task, same prompts for every model, our own harness
(details and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

| Model | Params | GSM8K (math) | BFCL simple (tool calls) | ARC-C (acc_norm) |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | 0.36B | 9.0 | 44.7 | 32.7 |
| Qwen2.5-0.5B-Instruct (start) | 0.49B | 43.7 | 45.7 | 32.0 |
| **Tiles-0.5B v2** | 0.49B | **46.0** | **79.0** | **33.7** |
| Tiles-0.5B v2, 8-bit | 0.49B | 43.7 | 79.7 | 34.0 |
| SmolLM2-1.7B-Instruct | 1.71B | 47.0 | 62.7 | 42.0 |
| Qwen2.5-1.5B-Instruct | 1.54B | 69.7 | 88.3 | 44.3 |

Honest reading:
- vs its starting point: **+33 points on tool calling**, math unchanged within noise (±2.9).
- vs the 3.5× larger SmolLM2-1.7B: better at tool calling, tied on math, worse on ARC.
- vs Qwen2.5-1.5B-Instruct: **worse on all three.** A 0.5B model does not catch a 1.5B model.
- Tool-calling scores favour Tiles partly because it was trained on the benchmark's output format.
- These are not official leaderboard numbers; compare rows within this table only.

## What worked, and what did not

1. **Merging different fine-tunes failed for the Coder variant.** All 10 merges of
   Qwen2.5-0.5B-Instruct with Qwen2.5-Coder-0.5B collapsed: Coder's weights are 46% (relative L2)
   away from the shared base, versus 4% for Instruct, so they sit in different basins.
2. **Extrapolating Instruct 1.2× away from the base** (free, no training) gave +20 points on tool
   calling but lost 6 on math.
3. **Training on human GSM8K solutions made math worse** (49 → 27 on dev): the model's own
   step-by-step reasoning is better than the terse human solutions.
4. **What worked: training on the model's own verified solutions.** The model solved GSM8K training
   problems, we kept only the correct ones (4,077 of 7,473), mixed them with 3,764 function-calling
   examples (Hermes/Glaive, Apache-2.0), and trained all transformer weights at a low learning rate.
5. **8-bit quantisation is free; plain 4-bit is not** (15–20 points lost at this size).

Full write-ups: [docs/PHASE2-4_REPORT.md](docs/PHASE2-4_REPORT.md),
[docs/experiments/](docs/experiments/), decisions in [DECISIONS.md](DECISIONS.md).

## How the training fits on 8 GB

All 358M transformer-block weights are trained in fp32 with bf16 autocast; the tied embedding matrix
(28% of the model) is frozen; Adafactor optimizer; gradient checkpointing; a chunked cross-entropy
that never builds the full 152k-vocabulary logits. Peak GPU memory 4.1 GB. See
[DECISIONS.md](DECISIONS.md) D-021 and `src/tiles/sft.py`.

## Repository

```
src/tiles/        merge.py (5 merge methods)  sft.py (trainer pieces)  quant.py (simulated Q8/Q4)
                  eval/ (harness)  config / seeding / run / manifest (reproducibility core)
scripts/          eval, merge, fine-tune, benchmark, download, upload, job-queue guard
configs/          merge and fine-tune configs (TOML)
data/manifests/   source, licence and SHA-256 of every model and dataset used
docs/             benchmarks, reports, pre-registration of the evaluation, RunPod guide
tests/            56 unit tests
```
Models, datasets, experiment outputs and the venv are not in git.

## Reproduce (Windows, one 8 GB NVIDIA GPU)

```powershell
python -m venv venv
. .\scripts\activate.ps1          # keeps all caches inside the project; offline by default
pip install -r requirements.lock   # torch needs the CUDA index, see pyproject.toml
# downloads are explicit; see CONTRIBUTING.md and data/manifests/*.json for pinned revisions
python -m unittest discover -s tests
python scripts\sft.py configs\sft\sft_v2_selfmath_tools.toml
```
`scripts/self_distill_math.py` regenerates the self-made math data (about 45 min).

## Licences

Code: see the repository licence file if present (not yet chosen; ask the owner). The model is
Apache-2.0 like its base; keep the Qwen attribution. Every dataset and model used has its licence
recorded in `data/manifests/`. The function-calling data is synthetic with undocumented generators,
so check it before any commercial use.

## Status

Phases 0–4 (foundation, evaluation harness, merging, fine-tuning, quantisation) done at ~0.5B. Next:
more solutions per math problem, a second epoch, then the same recipe on Qwen2.5-1.5B using rented
GPU time ([docs/runpod/RUNPOD_SETUP.md](docs/runpod/RUNPOD_SETUP.md)). Plan: [ROADMAP.md](ROADMAP.md).
