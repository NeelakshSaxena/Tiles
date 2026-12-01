"""Random seed conventions.

Rule: every run calls ``set_seed(config["experiment"]["seed"])`` exactly once at
start-up, before building data loaders or models. Sub-components that need their
own stream derive it with ``derive_seed(base, "component-name")`` instead of
inventing new magic numbers, so all randomness traces back to one recorded seed.

numpy and torch are seeded only if they are installed; Phase 0 has neither.
Full GPU determinism (``deterministic=True``) costs speed and is opt-in.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import random

MAX_SEED = 2**32 - 1


def derive_seed(base_seed: int, label: str) -> int:
    """Deterministically derive an independent seed for a named sub-component."""
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def set_seed(seed: int, deterministic: bool = False) -> dict[str, bool]:
    """Seed Python, and numpy/torch when available. Returns which RNGs were seeded."""
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in [0, {MAX_SEED}], got {seed}")
    seeded = {"python": True, "numpy": False, "torch": False}
    random.seed(seed)
    # Only affects subprocesses started after this point (hash randomization is
    # fixed at interpreter start-up); recorded so child workers inherit it.
    os.environ["PYTHONHASHSEED"] = str(seed)

    if importlib.util.find_spec("numpy") is not None:
        import numpy as np

        np.random.seed(seed)
        seeded["numpy"] = True

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)  # also seeds all CUDA devices
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        seeded["torch"] = True

    return seeded
