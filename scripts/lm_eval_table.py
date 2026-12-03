"""Collect lm-evaluation-harness results from experiments/lm_eval/ into one markdown table.

Usage:  python scripts/lm_eval_table.py [--out docs/lm_eval_results.md]
Missing cells are shown as '-' (the run did not produce a result), never filled in.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "experiments" / "lm_eval"

MODELS = [  # (key used in output folder names, display name, params)
    ("smollm2_360m_instruct", "SmolLM2-360M-Instruct", "0.36B"),
    ("qwen25_05b_instruct", "Qwen2.5-0.5B-Instruct (start)", "0.49B"),
    ("tiles_v2", "**Tiles-0.5B v2**", "0.49B"),
    ("smollm2_17b_instruct", "SmolLM2-1.7B-Instruct", "1.71B"),
    ("qwen25_15b_instruct", "Qwen2.5-1.5B-Instruct", "1.54B"),
]
# column name -> (task, metric key, shots/notes)
COLUMNS = [
    ("MMLU", "mmlu", "acc,none", "0-shot"),
    ("ARC-C (acc_norm)", "arc_challenge", "acc_norm,none", "0-shot"),
    ("ARC-E (acc)", "arc_easy", "acc,none", "0-shot"),
    ("HellaSwag (acc_norm)", "hellaswag", "acc_norm,none", "0-shot"),
    ("WinoGrande", "winogrande", "acc,none", "0-shot"),
    ("TruthfulQA MC2", "truthfulqa_mc2", "acc,none", "0-shot"),
    ("GSM8K strict", "gsm8k", "exact_match,strict-match", "5-shot"),
    ("GSM8K flexible", "gsm8k", "exact_match,flexible-extract", "5-shot"),
    ("GSM8K chat strict", "gsm8k_chat", "exact_match,strict-match", "5-shot, chat template"),
    ("GSM8K chat flexible", "gsm8k_chat", "exact_match,flexible-extract", "5-shot, chat template"),
    ("IFEval prompt-strict", "ifeval", "prompt_level_strict_acc,none", "0-shot, chat template"),
    ("IFEval inst-strict", "ifeval", "inst_level_strict_acc,none", "0-shot, chat template"),
]


def load(key: str) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for d in sorted(RUNS.glob(f"{key}-*")):
        for f in sorted(d.rglob("results_*.json")):  # later files overwrite earlier ones
            res = json.loads(f.read_text(encoding="utf-8")).get("results", {})
            if d.name.endswith("gsm8kchat"):  # same task name, different prompt format: keep apart
                res = {"gsm8k_chat": v for v in res.values()}
            merged.update(res)
    return merged


def cell(results: dict, task: str, metric: str) -> str:
    v = results.get(task, {}).get(metric)
    return f"{100 * v:.1f}" if isinstance(v, (int, float)) else "-"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    head = "| Model | Params | " + " | ".join(c[0] for c in COLUMNS) + " |"
    sep = "|---|---|" + "---|" * len(COLUMNS)
    rows = []
    for key, name, params in MODELS:
        r = load(key)
        rows.append(f"| {name} | {params} | " + " | ".join(cell(r, c[1], c[2]) for c in COLUMNS) + " |")
    text = "\n".join([head, sep, *rows]) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
