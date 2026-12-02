"""Supervised fine-tuning (full-parameter) for ~0.5B models on an 8 GB GPU.

Memory plan (DECISIONS D-021): fp32 master weights, bf16 autocast, gradient checkpointing,
tied embedding frozen, torch Adafactor (factored second moment, no momentum), and a chunked
cross-entropy that never materialises the full [tokens x 151,936] logits tensor.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tiles.eval.tasks import BFCL_INSTRUCTION, GSM8K_INSTRUCTION

IGNORE = -100

# ------------------------------------------------------------------ data → chat examples


def gsm8k_examples(rows: list[dict]) -> list[list[dict]]:
    """GSM8K train rows → [user, assistant] chats in the same format the eval prompt asks for."""
    out = []
    for r in rows:
        steps, answer = r["answer"].split("####")
        steps = re.sub(r"<<[^>]*>>", "", steps).strip()          # drop calculator annotations
        answer = answer.strip().replace(",", "")
        out.append([
            {"role": "user", "content": f"{GSM8K_INSTRUCTION}\n\nProblem: {r['question']}"},
            {"role": "assistant", "content": f"{steps}\nThe answer is {answer}."},
        ])
    return out


def _python_call(name: str, args: dict[str, Any]) -> str:
    return f"[{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})]"


def _tools_from_system(system: str) -> list[dict] | None:
    """The tool list is the last non-empty <tools>...</tools> block (the prompt also mentions
    the tags in prose, e.g. 'within <tools> </tools> XML tags')."""
    for block in reversed(re.findall(r"<tools>\s*(.*?)\s*</tools>", system, flags=re.DOTALL)):
        try:
            tools = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(tools, list) and tools:
            return [t.get("function", t) for t in tools]
    return None


def hermes_examples(records: list[dict], banned_questions: set[str] = frozenset()) -> list[list[dict]]:
    """Single-call Hermes/Glaive turns → [system, user, assistant] in the eval's call format.
    Keeps only the first user turn whose reply is exactly one tool call."""
    out = []
    for rec in records:
        conv = rec["conversations"]
        system = next((t["value"] for t in conv if t["from"] == "system"), "")
        tools = None
        if isinstance(rec.get("tools"), str):
            try:
                parsed = json.loads(rec["tools"])
                tools = [t.get("function", t) for t in parsed] if isinstance(parsed, list) and parsed else None
            except json.JSONDecodeError:
                tools = None
        tools = tools or _tools_from_system(system)
        if not tools:
            continue
        for i, turn in enumerate(conv[:-1]):
            if turn["from"] != "human":
                continue
            reply = conv[i + 1]
            if reply["from"] != "gpt":
                break
            calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply["value"], flags=re.DOTALL)
            if len(calls) != 1:
                break
            try:
                call = json.loads(calls[0])
                args = call["arguments"] if isinstance(call["arguments"], dict) else json.loads(call["arguments"])
            except (json.JSONDecodeError, KeyError, TypeError):
                break
            question = turn["value"].strip()
            if question.lower() in banned_questions:
                break
            out.append([
                {"role": "system", "content": BFCL_INSTRUCTION.format(functions=json.dumps(tools, indent=1))},
                {"role": "user", "content": question},
                {"role": "assistant", "content": _python_call(call["name"], args)},
            ])
            break
    return out


# ------------------------------------------------------------------ tokenisation with loss mask


def encode_chat(tok, messages: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    """Token ids and labels; only the final assistant message (and its end token) is trained on.
    Returns None if the prompt alone does not fit."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt; cannot mask")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    if len(p_ids) >= max_len - 8:
        return None
    ids = (p_ids + a_ids)[:max_len]
    labels = ([IGNORE] * len(p_ids) + a_ids)[:max_len]
    return ids, labels


# ------------------------------------------------------------------ loss


def chunked_ce(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Mean cross-entropy over labelled positions, computing logits `chunk` tokens at a time under
    activation checkpointing, so peak memory is one chunk of logits instead of the full sequence.
    hidden: [T, d] for positions predicting labels [T] (already shifted)."""
    keep = labels != IGNORE
    hidden, labels = hidden[keep], labels[keep]
    n = labels.numel()
    if n == 0:
        return hidden.sum() * 0.0

    def piece(h, y):
        return F.cross_entropy((h @ weight.T).float(), y, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, n, chunk):
        total = total + checkpoint(piece, hidden[s:s + chunk], labels[s:s + chunk], use_reentrant=False)
    return total / n


def sequence_loss(model, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Causal LM loss for one sequence (ids/labels: [T]) via the decoder body + chunked head."""
    hidden = model.model(input_ids=ids[None]).last_hidden_state[0]       # [T, d]
    return chunked_ce(hidden[:-1], model.lm_head.weight, labels[1:])


# ------------------------------------------------------------------ schedule / batching


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup then cosine decay to 10%."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order


def batches(order: list[int], size: int) -> Iterator[list[int]]:
    for s in range(0, len(order) - size + 1, size):  # drop the ragged tail
        yield order[s:s + size]
