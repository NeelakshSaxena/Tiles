# Qwen2.5-0.5B family baselines (harness v0)

- Date: 2026-12-02
- Question: how do the four same-base Apache-2.0 variants score on the pre-registered tasks?
- Hypothesis (written before running): no single variant is best on all three tasks, which would make them good merge ingredients.
- Harness: v0, `docs/eval/PREREGISTRATION.md`; greedy, bf16; instruct models with chat template
- Hardware: RTX 4060 Laptop 8 GB, torch 2.14.1+cu130, transformers 5.25.0, native Windows
- Models: manifests `data/manifests/Qwen__*.json` (pinned revisions)
- Git: no commits yet in the repo (runs record `commit: UNKNOWN`). Results are exploratory until rerun from a clean commit (conventions §2).
- Compute: ~30 min wall-clock total for 8 runs (4 models × dev + test)

## Results: test split (n = 300 per task; standard error ≈ ±2.6–2.9 points)

| Model | Prompt | GSM8K | BFCL simple | ARC-C acc | ARC-C acc_norm | Run id |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | plain | 34.3 | 56.3 | 28.7 | **33.0** | 20261202-044008 |
| Qwen2.5-0.5B-Instruct | chat | **43.7** | 45.7 | 25.7 | 32.0 | 20261202-044424 |
| Qwen2.5-Coder-0.5B | plain | 35.7 | **74.7** | 24.0 | 29.7 | 20261202-045028 |
| Qwen2.5-Coder-0.5B-Instruct | chat | 18.3 | 72.7 | 21.0 | 24.0 | 20261202-045643 |

Dev split (n = 100, used for tuning later): base 40 / 53 / 25 · Instruct 49 / 41 / 27 ·
Coder 39 / 71 / 22 · Coder-Instruct 20 / 57 / 19 (GSM8K / BFCL / ARC acc_norm).

## Interpretation

- The hypothesis holds: math is best in **Instruct**, tool calling in **Coder** (base), ARC in the
  general base/Instruct. That is the setup where merging has something to combine.
- ARC-Challenge zero-shot is close to chance (25%) for all four. At this size it is a weak signal;
  it is kept mainly to catch regressions in general knowledge.
- Our numbers are not comparable to published leaderboards (different prompts, zero-shot, subsets).
- BFCL failures inspected by hand (dev): the parser is not the bottleneck. Typical failures are
  wrong values (e.g. 13 vs 14) or JSON with arguments but no function name.

## Follow-up

Phase 2 target: a merge that beats the best ingredient on each task by more than the standard
error, or at least matches the best ingredient on each task at the same time (no single model
does today).
