"""Print a table of all eval runs (latest per model/split/mode), optionally filtered.

Usage:  python scripts/summarize_results.py [--split dev] [--filter merges]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split")
    p.add_argument("--filter", default="")
    args = p.parse_args()
    latest = {}
    for f in sorted((ROOT / "experiments").glob("*/results.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if args.split and r["split"] != args.split:
            continue
        if args.filter not in r["model"].replace("\\", "/"):
            continue
        if set(r["tasks"]) != {"gsm8k", "bfcl_simple", "arc_challenge"}:
            continue
        quant = (r.get("quant") or {}).get("format", "")
        latest[(r["model"], r["split"], r["chat"], quant)] = r  # later runs overwrite earlier ones
    rows = []
    for (model, split, chat, quant), r in latest.items():
        t = r["tasks"]
        g, b, a = t["gsm8k"]["acc"], t["bfcl_simple"]["acc"], t["arc_challenge"]["acc_norm"]
        name = Path(model).name + (f" [{quant}]" if quant else "")
        rows.append((round((g + b + a) / 3, 4), name, split, "chat" if chat else "plain", g, b, a, r["run_id"]))
    print(f"{'mean':>6} {'model':38} {'split':5} {'mode':5} {'gsm8k':>6} {'bfcl':>6} {'arc_n':>6}  run")
    for row in sorted(rows, reverse=True):
        print(f"{row[0]:6.3f} {row[1]:38} {row[2]:5} {row[3]:5} {row[4]:6.3f} {row[5]:6.3f} {row[6]:6.3f}  {row[7]}")


if __name__ == "__main__":
    main()
