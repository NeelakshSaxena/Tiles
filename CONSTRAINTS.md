# Constraints

Hard constraints are not negotiable without the owner's explicit written approval, recorded in
DECISIONS.md. Measured values come from `docs/research/environment_report.md` (2026-12-02).

## 1. Model ownership and training

| # | Constraint |
|---|---|
**Changed 2026-12-02 (DECISIONS D-012):** the owner approved the fallback in the original M1.
The project now starts from an openly licensed pretrained model. Original wording kept struck
through for the record.

| # | Constraint |
|---|---|
| M1 | Start from a **pretrained base licensed Apache-2.0 or MIT** (D-013), improved by merging, then full-parameter fine-tuning, then prune-and-distill. ~~Trained from random initialisation~~ is now a deferred research track only. |
| M2 | Inherited weights are allowed **only** from bases and merge ingredients that pass the licence policy in D-013. ~~No inherited pretrained weights.~~ |
| M3 | **LoRA is not the primary training strategy.** Allowed only as a cheap probe or to create a merge ingredient. |
| M4 | Existing models may be used as **teachers** for permissible data generation, evaluation, or research, subject to their licences/terms (§5). |
| M5 | The released weights are a **derivative work**: our changes are ours, but the base's licence, NOTICE and attribution travel with the model, and it is never described as trained from scratch. |
| M6 | Model is **dense** (no mixture-of-experts as the primary design). |
| M7 | Merges only combine models that share **the same base model** (same architecture, tokenizer and pretraining lineage). |

## 2. Hardware (measured)

| Resource | Value | Consequence |
|---|---|---|
| GPU | RTX 4060 Laptop, 8,188 MiB VRAM, CC 8.9, 100 W cap | Training ceiling ~300M (comfortable) to ~500M (tight) |
| System RAM | 15.4 GB | No CPU offload of 1B+ optimizer state |
| CPU | Core Ultra 7 155H, 16C/22T | Fine for tokenization/data processing at GB scale |
| Project disk | G: ~281 GB free | Chinchilla-scale data up to ~1.8B fits; over-trained corpora do not |
| System disk | C: ~6 GB free | **Nothing written to C:**; all caches redirected |
| Sustained throughput | UNKNOWN | Measure in Phase 1 |

## 3. Budget

| # | Constraint |
|---|---|
| B1 | Minimise money spent; near-zero is the goal. |
| B2 | **Do not assume paid compute.** |
| B3 | **No paid dependencies, APIs, services or infrastructure** without explicit approval. |
| B4 | **No large downloads** (datasets, model weights) without explicit approval. |
| B5 | **No expensive GPU workloads** without explicit approval. |

## 4. Deployment

| # | Target |
|---|---|
| D1 | Primary: runs within **8 GB VRAM** (weights + KV cache + runtime). |
| D2 | Secondary: runs efficiently on **mobile** (6–12 GB shared DRAM, CPU/GPU/NPU). Implies ~4-bit weights and a runtime that supports the architecture (llama.cpp / ExecuTorch / MLC). |
| D3 | Architecture should stay expressible in standard runtimes, or the cost of custom kernels is budgeted explicitly. |

## 5. Licensing and data

| # | Constraint |
|---|---|
| L1 | Every dataset has a manifest with source, licence and `license_verified` set by a human after reading the licence. |
| L2 | Data with unverified or incompatible licences is not used for training. |
| L3 | Teacher model outputs are used only where the model licence and service terms permit training other models on them; the check is recorded in DECISIONS.md. |
| L4 | Benchmarks/eval sets are kept out of training data (decontamination is checked, not assumed). |
| L5 | The release licence of our model must be compatible with all training data, teacher terms and **base-model licences** (decided before release). |
| L6 | **Base-model licence check** before any download: licence is Apache-2.0 or MIT, the repo's LICENSE file has been read (link + date recorded in the model's manifest), no extra usage restrictions in the card, and the same holds for every merge ingredient. Hub tags alone are not enough. |
| L7 | Apache-2.0 obligations on release: include the licence, keep NOTICE files, state that files were modified. |

## 6. Process and integrity

| # | Constraint |
|---|---|
| P1 | Reproducibility first: every run has config, seed, git commit and environment recorded. |
| P2 | Do not optimise for benchmark scores without reproducible evaluation. |
| P3 | Never fabricate benchmarks, findings, test results or compute availability. Unknown = "UNKNOWN". |
| P4 | Never delete user files or existing data. |
| P5 | Everything stays inside `G:\Projects\Tiles`. |
| P6 | Each phase stops for explicit approval before the next begins. |

## 7. Technical realities (derived, see compute_feasibility.md)

- Matching the 1e22–1e23 FLOP budgets of current 2B-class models is infeasible on this budget,
  which is why the project starts from a pretrained base (D-012).
- Merging is CPU/RAM-bound and local at all shortlisted sizes (stream tensors; 15.4 GB RAM).
- Full fine-tuning is local up to ~0.5B (8-bit optimizer states) and needs external, ideally
  free, compute at 1–2B.
- Windows-native tooling gaps may require WSL2 (D-011).
