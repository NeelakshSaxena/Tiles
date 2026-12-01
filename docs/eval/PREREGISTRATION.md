# Evaluation pre-registration (harness v0)

Registered 2026-12-02, **before** any merge or fine-tune exists. Changing anything below requires
a new harness version (v1, ...) and re-running baselines; results across versions are not compared.

## Rules

1. **Two splits per task, fixed:** seeded shuffle (seed `20261202`) of the task's ids; first 100 =
   **dev**, next 300 = **test** (`tiles.eval.tasks.split_ids`). Merge weights, data mixes and all
   other choices are tuned on **dev only**. **test** is run once per candidate that is reported.
2. Greedy decoding, bf16, no sampling; batch size does not change outputs (tested).
3. Instruct models are prompted with their chat template (`--chat`); base models with the plain
   prompt. A merged model is evaluated both ways and the mode is reported.
4. A result counts as an improvement only if it beats **every ingredient** on test and the gap is
   larger than the binomial standard error (≈ ±2.9 points at n=300, p=0.5).
5. Every reported number cites its run id (`experiments/<run>/results.json`).

## Tasks

| Task | Skill | Source (licence) | Metric | Prompting |
|---|---|---|---|---|
| `gsm8k` | multi-step math reasoning | openai/gsm8k test, rev 740312a (MIT) | exact match of final number | zero-shot, "think step by step … The answer is N.", 384 new tokens |
| `bfcl_simple` | tool / function calling | gorilla-llm BFCL v3 `simple`, rev 61fc060 (Apache-2.0) | AST match: right function, all required args, values within the allowed set | function schemas in JSON, answer as `[f(a=1)]`; JSON/`<tool_call>` output also accepted; 128 new tokens |
| `arc_challenge` | science / commonsense reasoning, knowledge | allenai/ai2_arc ARC-Challenge test, rev 210d026 (CC-BY-SA-4.0) | log-likelihood choice: `acc` and per-character `acc_norm` | "Question: … Answer:" + each choice |

Evaluation data is never used for training (CONSTRAINTS L4).

## Pre-registered but not yet run

| Task | Why deferred |
|---|---|
| HumanEval / MBPP (code) | Needs executing model-written code; requires an agreed sandbox (owner decision). |
| IFEval (instruction following / conversation) | Needs its rule-checking code; planned for harness v1. |

## Comparison models

Phase 1–4: the four Qwen2.5-0.5B variants (base, Instruct, Coder, Coder-Instruct) are the
baselines every merge must beat. External 2B-class / 4–8B comparison models are chosen and
registered before Phase 7.
