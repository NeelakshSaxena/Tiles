"""Rejection-sampling self-distillation data for math (STaR-style, verifiable reward).

A model solves GSM8K *train* problems with the eval prompt; only solutions whose final answer
matches the reference are kept. Training on these keeps the model's own reasoning style (the terse
human GSM8K solutions made it worse, see DECISIONS D-022) while filtering out wrong reasoning.

Usage:  python scripts/self_distill_math.py --model models/merges/expo_i_s12 [--limit N] [--samples K]
Output: data/processed/sft/gsm8k_selfgen__<model>.jsonl + manifest.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tiles.eval.runner import generate
from tiles.eval.scoring import gsm8k_extract, gsm8k_reference
from tiles.eval.tasks import GSM8K_INSTRUCTION, _read_parquet
from tiles.manifest import build_manifest, save_manifest
from tiles.run import setup_logging
from tiles.seeding import set_seed

ROOT = Path(__file__).resolve().parent.parent


def verified_solution(row: dict, user: str, output: str) -> dict | None:
    """Keep a generation only if its extracted final answer equals the reference. The text is
    normalised to end with exactly one 'The answer is N.' line (the eval's requested format):
    anything after an existing 'The answer is' is cut, otherwise the line is appended. A
    generation cut off by the token limit has no final answer and is dropped by the check."""
    ref = gsm8k_reference(row["answer"])
    if gsm8k_extract(output) != ref:
        return None
    pos = output.rfind("The answer is")
    body = output[:pos] if pos >= 0 else output
    return {"question": row["question"], "user": user, "solution": f"{body.rstrip()}\nThe answer is {ref}."}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=0, help="first N problems only (0 = all)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=384)
    args = p.parse_args()
    logger = setup_logging()
    set_seed(0)

    rows = _read_parquet(ROOT / "data" / "raw" / "sft" / "gsm8k_train" / "main" / "train-00000-of-00001.parquet")
    if args.limit:
        rows = rows[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    users = [f"{GSM8K_INSTRUCTION}\n\nProblem: {r['question']}" for r in rows]
    prompts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
               for u in users]
    start = time.perf_counter()
    outs = generate(model, tok, prompts, args.max_new_tokens, args.batch_size)   # greedy
    name = f"gsm8k_selfgen__{Path(args.model).name}"
    out_dir = ROOT / "data" / "processed" / "sft" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # keep every raw generation so the filter can be changed without regenerating (45 min)
    with (out_dir / "raw_generations.jsonl").open("w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"question": r["question"], "reference": gsm8k_reference(r["answer"]), "output": o}) + "\n")
    kept = [k for k in (verified_solution(r, u, o) for r, u, o in zip(rows, users, outs)) if k]
    with (out_dir / "data.jsonl").open("w", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")
    manifest = build_manifest(
        name, out_dir, source_url="data/manifests/sft__gsm8k_train.json", license="MIT", license_verified=True,
        notes=f"Derived: greedy solutions by {args.model} to GSM8K train problems, kept only if the final "
              f"answer matches the reference ({len(kept)}/{len(rows)}). Script scripts/self_distill_math.py. "
              "Generator is Apache-2.0 (Qwen2.5 lineage).")
    save_manifest(manifest, ROOT / "data" / "manifests" / f"{name}.json")
    logger.info("kept %d / %d (%.1f%%) in %.1f min -> %s", len(kept), len(rows), 100 * len(kept) / len(rows),
                (time.perf_counter() - start) / 60, out_dir)


if __name__ == "__main__":
    main()
