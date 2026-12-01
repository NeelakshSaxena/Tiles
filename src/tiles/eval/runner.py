"""Run a model on a task: batched greedy generation and multiple-choice log-likelihood."""

from __future__ import annotations

import time
from typing import Any

import torch

from tiles.eval.scoring import bfcl_simple_correct, gsm8k_extract, parse_function_calls, pick_choice
from tiles.eval.tasks import Example

MAX_NEW_TOKENS = {"gsm8k": 384, "bfcl_simple": 128}


def _render(tok, ex: Example, use_chat: bool) -> str:
    if use_chat and ex.messages:
        return tok.apply_chat_template(ex.messages, tokenize=False, add_generation_prompt=True)
    return ex.prompt


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs: list[str] = []
    # longest prompts first so padding waste is small within a batch; restore order after
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    results: dict[int, str] = {}
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            results[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    outs = [results[i] for i in range(len(prompts))]
    return outs


@torch.no_grad()
def choice_logprobs(model, tok, context: str, choices: list[str]) -> list[float]:
    """Sum of log-probs of each choice continuation given the context (one batch per question)."""
    ctx_ids = tok(context, add_special_tokens=False)["input_ids"]
    seqs = [ctx_ids + tok(c, add_special_tokens=False)["input_ids"] for c in choices]
    width = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        mask[r, :len(s)] = 1
    ids, mask = ids.to(model.device), mask.to(model.device)
    logprobs = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
    scores = []
    for r, s in enumerate(seqs):
        positions = range(len(ctx_ids), len(s))
        scores.append(sum(logprobs[r, p - 1, s[p]].item() for p in positions))
    return scores


def run_task(task: str, model, tok, examples: list[Example], use_chat: bool, batch_size: int = 16) -> dict[str, Any]:
    start = time.perf_counter()
    records = []
    if task == "arc_challenge":
        for ex in examples:
            scores = choice_logprobs(model, tok, ex.prompt, ex.choices)
            pred = pick_choice(scores)
            pred_norm = pick_choice(scores, [len(c) for c in ex.choices])
            records.append({"id": ex.id, "pred": pred, "pred_norm": pred_norm, "answer": ex.answer,
                            "correct": pred == ex.answer, "correct_norm": pred_norm == ex.answer})
        metrics = {"acc": _mean(r["correct"] for r in records),
                   "acc_norm": _mean(r["correct_norm"] for r in records)}
    else:
        prompts = [_render(tok, ex, use_chat) for ex in examples]
        completions = generate(model, tok, prompts, MAX_NEW_TOKENS[task], batch_size)
        for ex, out in zip(examples, completions):
            if task == "gsm8k":
                pred = gsm8k_extract(out)
                ok = pred == ex.answer
            else:
                pred = parse_function_calls(out)
                ok = bfcl_simple_correct(pred, ex.answer, ex.meta["function"])
            records.append({"id": ex.id, "output": out, "pred": repr(pred), "answer": repr(ex.answer), "correct": ok})
        metrics = {"acc": _mean(r["correct"] for r in records)}
    metrics.update(n=len(records), seconds=round(time.perf_counter() - start, 1))
    return {"metrics": metrics, "records": records}


def _mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else 0.0
