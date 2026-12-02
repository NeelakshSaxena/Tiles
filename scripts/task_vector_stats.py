"""Relative distance of each model from a base: ||θ_i − θ_b|| / ||θ_b|| over all tensors, plus cosine
between task vectors. Large distances predict that simple merges fail (loss barrier).

Usage:  python scripts/task_vector_stats.py BASE MODEL [MODEL ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors import safe_open


def main(base: str, models: list[str]) -> None:
    hb = safe_open(str(Path(base) / "model.safetensors"), framework="pt")
    hs = [safe_open(str(Path(m) / "model.safetensors"), framework="pt") for m in models]
    base_sq = 0.0
    diff_sq = [0.0] * len(models)
    dots = {}
    for key in hb.keys():
        b = hb.get_tensor(key).float()
        base_sq += (b * b).sum().item()
        taus = [h.get_tensor(key).float() - b for h in hs]
        for i, t in enumerate(taus):
            diff_sq[i] += (t * t).sum().item()
            for j in range(i + 1, len(taus)):
                dots[(i, j)] = dots.get((i, j), 0.0) + (t * taus[j]).sum().item()
    for i, m in enumerate(models):
        print(f"{Path(m).name:40} rel. distance {diff_sq[i] ** 0.5 / base_sq ** 0.5:.4f}")
    for (i, j), d in dots.items():
        print(f"cos(tau[{Path(models[i]).name}], tau[{Path(models[j]).name}]) = {d / (diff_sq[i] * diff_sq[j]) ** 0.5:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
