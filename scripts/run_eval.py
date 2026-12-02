"""Evaluate one local model on the pre-registered tasks and record the run.

Usage:
  python scripts/run_eval.py --model models/Qwen__Qwen2.5-0.5B-Instruct --split dev [--chat]
  (--chat uses the model's chat template; use it for instruct models, per PREREGISTRATION.md)

Writes experiments/<run>/ (config copy, metadata, run.log) plus results.json and
per-example predictions in records_<task>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tiles.eval import HARNESS_VERSION
from tiles.eval.runner import run_task
from tiles.eval.tasks import TASKS
from tiles.run import create_run, log_metrics, setup_logging, write_json
from tiles.seeding import set_seed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--quant", choices=["q8_0", "q4_0"], help="simulated weight-only quantisation (tiles.quant)")
    args = p.parse_args()

    model_name = Path(args.model).name
    tag = f"_{args.quant}" if args.quant else ""
    cfg = (f'[experiment]\nname = "eval_{model_name.replace(".", "-")}{tag}_{args.split}"\nseed = 0\n'
           f'[eval]\nharness = "{HARNESS_VERSION}"\nmodel = "{Path(args.model).as_posix()}"\n'
           f'split = "{args.split}"\nchat = {str(args.chat).lower()}\ntasks = {json.dumps(args.tasks)}\n'
           f'batch_size = {args.batch_size}\nquant = "{args.quant or ""}"\n')
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "eval.toml"
        cfg_path.write_text(cfg, encoding="utf-8")
        run_dir, meta = create_run(cfg_path)
    logger = setup_logging(run_dir)
    set_seed(0)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    quant_stats = None
    if args.quant:
        from tiles.quant import quantize_model_
        quant_stats = quantize_model_(model, args.quant)
        logger.info("simulated quantisation: %s", quant_stats)
    logger.info("model %s loaded; split=%s chat=%s", args.model, args.split, args.chat)

    results = {"model": args.model, "split": args.split, "chat": args.chat,
               "harness": HARNESS_VERSION, "run_id": meta["run_id"], "quant": quant_stats, "tasks": {}}
    for i, task in enumerate(args.tasks):
        examples = TASKS[task](args.split)
        out = run_task(task, model, tok, examples, use_chat=args.chat, batch_size=args.batch_size)
        results["tasks"][task] = out["metrics"]
        with (run_dir / f"records_{task}.jsonl").open("w", encoding="utf-8") as f:
            for r in out["records"]:
                f.write(json.dumps(r) + "\n")
        log_metrics(run_dir, i, task=task, **out["metrics"])
        logger.info("%s: %s", task, out["metrics"])
    write_json(run_dir / "results.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
