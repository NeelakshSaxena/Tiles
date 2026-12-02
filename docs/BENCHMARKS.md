# Benchmarks: Tiles-0.5B v2 against other open models

Measured 2026-12-02 on one RTX 4060 Laptop (8 GB) with our own harness v0
(`docs/eval/PREREGISTRATION.md`). Every row is the **held-out test split, 300 questions per task**,
greedy decoding, bf16, the model's own chat template, and identical prompts for every model.
Standard error is about ±2.6 points for ARC and ±2.7–2.9 for the other two.

| Model | Params | GSM8K (math) | BFCL v3 simple (tool calls) | ARC-Challenge (acc_norm) | Run id |
|---|---|---|---|---|---|
| SmolLM2-360M-Instruct | 0.36B | 9.0 | 44.7 | 32.7 | 20261202-220854 |
| Qwen2.5-0.5B-Instruct (Tiles' starting point) | 0.49B | 43.7 | 45.7 | 32.0 | 20261202-044424 |
| **Tiles-0.5B v2** | 0.49B | **46.0** | **79.0** | **33.7** | 20261202-181652 |
| Tiles-0.5B v2, 8-bit (simulated Q8_0) | 0.49B | 43.7 | 79.7 | 34.0 | 20261202-182127 |
| SmolLM2-1.7B-Instruct | 1.71B | 47.0 | 62.7 | 42.0 | 20261202-221958 |
| Qwen2.5-1.5B-Instruct | 1.54B | 69.7 | 88.3 | 44.3 | 20261202-221449 |

All models are Apache-2.0. Run ids point to `experiments/<run id>_eval_.../results.json`
(per-question predictions are in `records_*.jsonl` next to it; not committed, regenerate with
`scripts/run_eval.py`).

## What this does and does not show

- **Tiles v2 beats its own starting point on tool calling by 33 points** and keeps math (the
  46.0 vs 43.7 difference is within noise).
- **Against a model 3.5× larger (SmolLM2-1.7B-Instruct):** tool calling 79.0 vs 62.7 (clear win),
  math 46.0 vs 47.0 (tie within noise), ARC 33.7 vs 42.0 (clear loss).
- **Against Qwen2.5-1.5B-Instruct, Tiles v2 loses on every task** (math 46.0 vs 69.7, tools 79.0
  vs 88.3, ARC 33.7 vs 44.3). A 0.5B fine-tune does not close the gap to a 1.5B model from the
  same family; it narrows it on tool calling only.
- **The tool-calling comparison is not like-for-like.** Tiles was fine-tuned on examples in the exact
  output format the benchmark prompt asks for (`[func(arg=value)]`); the other models were not.
  Part of Tiles' gain is format compliance, not new capability. Some of the other models' misses are
  near-correct calls with a wrong value or a malformed bracket, and a differently worded prompt
  might change their scores.
- **Our numbers are not official leaderboard scores.** The checker re-implements only BFCL's
  "simple" single-call category, GSM8K is zero-shot with our own prompt, ARC is zero-shot
  log-likelihood. Published numbers for these models use other prompts and few-shot settings and
  will differ. Compare rows within this table only.
- **Selection:** Tiles v2 was the best of three candidates chosen on a separate 100-question dev
  split and then run once on test. The test split was not used for training or tuning, but
  picking the best of three leaves a small optimistic bias.
- ARC-Challenge zero-shot is near the 25% chance level for sub-1B models; treat it as a regression
  check, not as evidence of reasoning ability.

## Reproduce

```powershell
. .\scripts\activate.ps1
python scripts\run_eval.py --model models\sft\sft_v2_selfmath_tools --split test --chat
python scripts\summarize_results.py --split test
```
(The comparison models are downloaded with `scripts/download_model.py` at the revisions pinned in
`data/manifests/`.)
