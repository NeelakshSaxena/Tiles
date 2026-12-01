"""Pure scoring functions for the pre-registered tasks (no model, no I/O)."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

# ---------------------------------------------------------------- GSM8K

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def gsm8k_reference(answer_field: str) -> str:
    """GSM8K reference answers end with '#### <number>'."""
    return normalize_number(answer_field.split("####")[-1])


def normalize_number(text: str) -> str:
    text = text.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        value = float(text)
    except ValueError:
        return text
    return str(int(value)) if value == int(value) else str(value)


def gsm8k_extract(completion: str) -> str | None:
    """Prefer 'The answer is N' / '#### N' / \\boxed{N}; otherwise the last number in the text."""
    for pattern in (rf"answer is\s*:?\s*\$?({_NUM})", rf"####\s*\$?({_NUM})", rf"\\boxed\{{\s*\$?({_NUM})"):
        hits = re.findall(pattern, completion, flags=re.IGNORECASE)
        if hits:
            return normalize_number(hits[-1])
    hits = re.findall(_NUM, completion)
    return normalize_number(hits[-1]) if hits else None


# ---------------------------------------------------------------- BFCL (simple, AST match)


def parse_function_calls(text: str) -> list[tuple[str, dict[str, Any]]] | None:
    """Parse model output into [(name, kwargs)]. Accepts python-style calls
    `[f(a=1)]` / `f(a=1)` and JSON tool calls `{"name": ..., "arguments": {...}}`
    (also inside <tool_call> tags or code fences). Returns None if unparseable."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    tagged = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
    candidates = tagged or [text]

    calls: list[tuple[str, dict[str, Any]]] = []
    for cand in candidates:
        parsed = _parse_json_call(cand)
        if parsed is None:
            parsed = _parse_python_calls(cand)
        if parsed is None:
            return None
        calls.extend(parsed)
    return calls or None


def _parse_json_call(text: str) -> list[tuple[str, dict[str, Any]]] | None:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    objs = obj if isinstance(obj, list) else [obj]
    out = []
    for o in objs:
        if not isinstance(o, dict) or "name" not in o:
            return None
        args = o.get("arguments", o.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict):
            return None
        out.append((str(o["name"]), args))
    return out


def _parse_python_calls(text: str) -> list[tuple[str, dict[str, Any]]] | None:
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return None
    node = tree.body
    nodes = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
    out = []
    for n in nodes:
        if not isinstance(n, ast.Call) or n.args:
            return None
        name = _dotted_name(n.func)
        if name is None:
            return None
        try:
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in n.keywords if kw.arg}
        except (ValueError, SyntaxError):
            return None
        out.append((name, kwargs))
    return out


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _norm_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return re.sub(r"[\s,./\-_*^]", "", v).lower()  # BFCL-style lenient string match
    if isinstance(v, (list, tuple)):
        return [_norm_value(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_value(x) for k, x in v.items()}
    return v


def bfcl_simple_correct(
    calls: list[tuple[str, dict[str, Any]]] | None,
    ground_truth: list[dict[str, dict[str, list[Any]]]],
    function_schema: dict[str, Any],
) -> bool:
    """Exactly one call; right function; every given arg allowed; every required arg present;
    every omitted arg optional (its allowed values include "")."""
    if not calls or len(calls) != 1 or len(ground_truth) != 1:
        return False
    name, args = calls[0]
    (gt_name, gt_args), = ground_truth[0].items()
    if name != gt_name:
        return False
    required = set(function_schema.get("parameters", {}).get("required", []))
    for arg, allowed in gt_args.items():
        if arg not in args:
            if arg in required or "" not in allowed:
                return False
            continue
        if _norm_value(args[arg]) not in [_norm_value(a) for a in allowed if a != ""]:
            return False
    return all(arg in gt_args for arg in args)


# ---------------------------------------------------------------- multiple choice


def pick_choice(logprob_sums: list[float], lengths: list[int] | None = None) -> int:
    """argmax of total log-prob, or of per-character log-prob when lengths are given (acc_norm)."""
    scores = logprob_sums if lengths is None else [s / max(n, 1) for s, n in zip(logprob_sums, lengths)]
    return max(range(len(scores)), key=scores.__getitem__)
