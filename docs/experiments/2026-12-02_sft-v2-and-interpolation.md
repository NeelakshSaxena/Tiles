# Fine-tune v2 (own verified math + tool calls) and interpolation merges

- Date: 2026-12-02 · Harness v0 · laptop RTX 4060 8 GB
- Config: `configs/sft/sft_v2_selfmath_tools.toml` (init Qwen2.5-0.5B-Instruct, Adafactor lr 3e-4,
  1 epoch, 487 steps, 24 min, peak 4.08 GiB)
- Data: 4,077 of Instruct's own GSM8K-train solutions whose final answer matched the reference
  (rejection sampling, `data/processed/sft/gsm8k_selfgen__Qwen__Qwen2.5-0.5B-Instruct/`, raw
  generations kept) + 3,764 Hermes/Glaive single tool calls.
- Hypothesis (before running): training on the model's own verified reasoning, at a lower learning
  rate, keeps GSM8K near Instruct's level while gaining tool calling.

## Test split (n = 300 per task, SE ≈ ±2.6–2.9)

| Model | GSM8K | BFCL simple | ARC-C acc_norm | Run |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct (start) | 43.7 | 45.7 | 32.0 | 20261202-044424 |
| Qwen2.5-Coder-0.5B (best BFCL baseline) | 35.7 | 74.7 | 29.7 | 20261202-045028 |
| expo merge (previous best) | 37.7 | 65.3 | 31.7 | 20261202-132152 |
| **sft_v2 (Tiles-0.5B v2)** | **46.0** | **79.0** | **33.7** | 20261202-181652 |
| sft_v2, 8-bit (Q8_0, simulated) | 43.7 | 79.7 | 34.0 | 20261202-182127 |
| 50/50 blend sft_v2 + Instruct | 39.3 | 80.3 | 34.3 | 20261202-180814 |
| 50/50 blend sft_v2 + expo | 38.7 | 80.0 | 33.3 | 20261202-181233 |

## Dev split (n = 100), used to choose what to test

sft_v2 41/74/27; blend v2+Instruct 47/76/26; blend v2+expo 45/75/26; v2 extrapolated ×1.1
41/76/28, ×1.2 33/75/28; blends v2/expo 0.6/0.4 43/75/27, 0.4/0.6 42/77/27; v2/Instruct 0.7/0.3 41/75/26.

## Interpretation

- Hypothesis supported. v2 keeps math (46.0 vs 43.7, within the standard error, so "no loss"
  rather than "gain") and lifts tool calling by **+33 points** (beyond Coder-0.5B, which was
  pretrained on trillions of code tokens). ARC is unchanged.
- The change that mattered was the math data: the model's own verified solutions (v2) instead of
  terse human solutions (v1 lost 22 points), plus a lower learning rate (3e-4 vs 1e-3).
- Dev and test disagree on GSM8K ordering (dev favoured the blends, test favours v2). With n = 100
  the dev GSM8K numbers are ±5 points, so the merges' apparent dev advantage was noise. Three
  candidates were run on test; picking the best of three introduces a small selection bias.
- 8-bit costs nothing measurable (differences within noise).
- Caveat (D-020): part of the BFCL gain is learning the requested output format.
