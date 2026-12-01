# Phase 1 completion report: tooling, base model and evaluation harness

Date: 2026-12-02 · Status: **complete** (owner handed over control overnight; Phase 2 started
without waiting, as instructed).

## 1. Completed

| Item | Result | Evidence |
|---|---|---|
| Tools in `venv/` only | torch 2.14.1+cu130 (CUDA OK, bf16 OK), transformers 5.25.0, safetensors, numpy, huggingface_hub, pyarrow | `requirements.lock`, `logs/pip_*.log` |
| Licence check before download | 4 Qwen2.5-0.5B repos: LICENSE = unmodified Apache-2.0 (identical sha256), card `license: apache-2.0`, no NOTICE, no extra terms | manifests `data/manifests/Qwen__*.json` (`license_verified: true`, notes) |
| Models | base, Instruct, Coder, Coder-Instruct at pinned commits, 4 × 1.0 GB in `models/` | `scripts/download_model.py`, manifests |
| Eval data | GSM8K test (MIT), ARC-Challenge test (CC-BY-SA-4.0), BFCL v3 simple (Apache-2.0), ~1 MB | `scripts/fetch_eval_data.py`, `data/manifests/eval__*.json` |
| GPU measurements | 30.5 TFLOPS bf16 matmul; 0.5B full train step fits at batch 1 × 1024 (4.0 GiB); larger batches OOM on 152k-vocab logits | `logs/bench_gpu.json`, compute_feasibility.md §0 |
| Eval harness v0 + pre-registration | 3 tasks, fixed dev/test splits, rules written before any merge | `src/tiles/eval/`, `docs/eval/PREREGISTRATION.md` |
| Baselines | 4 models × dev + test | `docs/experiments/2026-12-02_qwen25-05b-baselines.md` |
| Tests | **37/37 pass** (`python -m unittest discover -s tests`, 9 s) | |

## 2. Baselines (test, n=300)

| Model | GSM8K | BFCL simple | ARC-C acc_norm |
|---|---|---|---|
| base | 34.3 | 56.3 | 33.0 |
| Instruct | **43.7** | 45.7 | 32.0 |
| Coder | 35.7 | **74.7** | 29.7 |
| Coder-Instruct | 18.3 | 72.7 | 24.0 |

No variant is best everywhere: a good starting point for merging.

## 3. Problems met and how they were handled

1. **C: free space fell 6.1 → 1.75 GB** during the first torch install: old pip buffered the 2 GB
   wheel in RAM → `MemoryError` → Windows grew `C:\pagefile.sys` (9.2 GB). Not a download. Fixed by
   upgrading pip in venv and `--no-cache-dir` (D-018). C: has since recovered to **3.49 GB**. pip
   cache, HF cache, torch cache and Temp on C: are unchanged from the start-of-phase snapshot.
2. **transformers fetched and tried to run third-party "hub kernels"** on `model.train()`. Deleted;
   environment now offline by default (D-016).
3. Permission check blocked the eval-data download until the owner approved it explicitly; approved.

## 4. Disk use (all on G:)
models 3.7 GB · venv 3.3 GB · project `.cache` 87 MB.

## 5. Next
Phase 2: model merging on the dev split, then test on the best candidates.
