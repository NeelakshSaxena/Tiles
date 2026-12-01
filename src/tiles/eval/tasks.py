"""Task loading, pre-registered dev/test splits and prompt construction."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tiles.eval.scoring import gsm8k_reference

EVAL_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "eval"

# Pre-registered (docs/eval/PREREGISTRATION.md). Never change for harness v0.
SPLIT_SEED = 20261202
DEV_SIZE = 100
TEST_SIZE = 300


@dataclass
class Example:
    id: str
    prompt: str = ""                       # for generation tasks
    messages: list[dict] = field(default_factory=list)  # chat form of the same prompt
    choices: list[str] = field(default_factory=list)    # for multiple-choice tasks
    answer: Any = None
    meta: dict = field(default_factory=dict)


def split_ids(ids: list[str], split: str) -> list[str]:
    """Deterministic dev/test split: seeded shuffle, first DEV_SIZE = dev, next TEST_SIZE = test."""
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    order = sorted(ids)
    random.Random(SPLIT_SEED).shuffle(order)
    if len(order) < DEV_SIZE + TEST_SIZE:
        raise ValueError(f"need at least {DEV_SIZE + TEST_SIZE} examples, got {len(order)}")
    return order[:DEV_SIZE] if split == "dev" else order[DEV_SIZE:DEV_SIZE + TEST_SIZE]


def _read_parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - depends on environment
        raise RuntimeError("reading parquet needs pyarrow installed in venv/") from e
    return pq.read_table(path).to_pylist()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _select(examples: list[Example], split: str) -> list[Example]:
    by_id = {e.id: e for e in examples}
    return [by_id[i] for i in split_ids(list(by_id), split)]


# ---------------------------------------------------------------- GSM8K

GSM8K_INSTRUCTION = (
    "Solve the math problem. Think step by step, then finish with a line of the form "
    "'The answer is N.' where N is a number."
)


def load_gsm8k(split: str, root: Path = EVAL_DIR) -> list[Example]:
    rows = _read_parquet(root / "gsm8k" / "main" / "test-00000-of-00001.parquet")
    examples = []
    for i, r in enumerate(rows):
        user = f"{GSM8K_INSTRUCTION}\n\nProblem: {r['question']}"
        examples.append(Example(
            id=f"gsm8k-{i}",
            prompt=f"{user}\n\nSolution:",
            messages=[{"role": "user", "content": user}],
            answer=gsm8k_reference(r["answer"]),
        ))
    return _select(examples, split)


# ---------------------------------------------------------------- ARC-Challenge


def load_arc(split: str, root: Path = EVAL_DIR) -> list[Example]:
    rows = _read_parquet(root / "arc_challenge" / "ARC-Challenge" / "test-00000-of-00001.parquet")
    examples = []
    for r in rows:
        labels = list(r["choices"]["label"])
        examples.append(Example(
            id=r["id"],
            prompt=f"Question: {r['question']}\nAnswer:",
            choices=[" " + t for t in r["choices"]["text"]],
            answer=labels.index(r["answerKey"]),
        ))
    return _select(examples, split)


# ---------------------------------------------------------------- BFCL simple

BFCL_INSTRUCTION = (
    "You are an expert in composing function calls. Given the question and the available "
    "functions, respond with ONLY the function call in the format [func_name(param1=value1, "
    "param2=value2)]. Do not add any other text.\n\nAvailable functions (JSON):\n{functions}"
)


def load_bfcl_simple(split: str, root: Path = EVAL_DIR) -> list[Example]:
    base = root / "bfcl_simple"
    questions = _read_jsonl(base / "BFCL_v3_simple.json")
    answers = {a["id"]: a["ground_truth"] for a in _read_jsonl(base / "possible_answer" / "BFCL_v3_simple.json")}
    examples = []
    for q in questions:
        functions = q["function"]
        system = BFCL_INSTRUCTION.format(functions=json.dumps(functions, indent=1))
        user = "\n".join(m["content"] for m in q["question"][0] if m["role"] == "user")
        examples.append(Example(
            id=q["id"],
            prompt=f"{system}\n\nQuestion: {user}\nFunction call:",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            answer=answers[q["id"]],
            meta={"function": functions[0]},
        ))
    return _select(examples, split)


TASKS = {"gsm8k": load_gsm8k, "arc_challenge": load_arc, "bfcl_simple": load_bfcl_simple}
