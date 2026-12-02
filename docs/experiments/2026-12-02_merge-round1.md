# Merge round 1: Instruct + Coder (negative result)

- Date: 2026-12-02 · Harness v0 · dev split (n=100 per task) · configs `configs/merges/*.toml`
- Question: can weight-space merges combine Instruct's math (GSM8K 49%) with Coder's tool calling
  (BFCL 71%)?
- Hypothesis (before running): at least one TIES/DARE/task-arithmetic merge matches the best
  ingredient on both tasks.
- Git: commit eb7c9ae + uncommitted merge code (exploratory)

## Results (dev; GSM8K / BFCL / ARC acc_norm; best of chat/plain prompting shown)

| Merge | GSM8K | BFCL | ARC |
|---|---|---|---|
| *Instruct (ingredient)* | *49* | *41* | *27* |
| *Coder (ingredient)* | *39* | *71* | *22* |
| task arithmetic λ=1.0 (I+C−B), plain | 31 | 60 | 22 |
| task arithmetic λ=0.7 | 8 | 3 | 21 |
| task arithmetic weights 1.0/0.6 | 4 | 0 | 22 |
| linear 50/50 (I, C) | 3 | 0 | 18 |
| SLERP t=0.5 | 3 | 0 | 25 |
| TIES d=0.5 | 0 | 0 | 23 |
| TIES d=0.7 | 0 | 0 | 20 |
| DARE-TIES d=0.5 | 2 | 0 | 31 |
| TIES 3-way (I, C, CI) d=0.5 | 0 | 0 | 23 |
| DARE-TIES 3-way d=0.3 | 1 | 0 | 30 |

Run ids: `experiments/*_eval_<merge>_dev/results.json` (20261202-0508 … 0600).

## Diagnosis

`scripts/task_vector_stats.py` (relative L2 distance from Qwen2.5-0.5B base):

| Model | ‖θ − θ_base‖ / ‖θ_base‖ |
|---|---|
| Instruct | 0.042 |
| Coder | **0.464** |
| Coder-Instruct | 0.561 |

cos(τ_Instruct, τ_Coder) = 0.13. Coder is a continued-pretraining of the base on trillions of code
tokens, so it sits in a different basin; interpolating towards it crosses a loss barrier. Outputs
degrade into repetition and Chinese/English switching, not random noise, consistent with that.
Sanity: Instruct ⊕ Instruct (linear) reproduces Instruct exactly (BFCL dev 41/41), so the merge
code is not the cause.

## Interpretation / decision

Hypothesis rejected. Merging needs ingredients that are close to a shared parent (DECISIONS D-019).
Next: (1) extrapolation of Instruct away from base (round 2), (2) fine-tune-then-merge with our own
fine-tunes of Instruct (Phase 3).
