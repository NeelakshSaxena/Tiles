"""Merge models from a TOML experiment config into models/merges/<experiment.name>/.

Config format (configs/merges/*.toml):

    [experiment]
    name = "ties_ic_d05"
    seed = 0
    [merge]
    method = "ties"
    models = ["models/Qwen__Qwen2.5-0.5B-Instruct", "models/Qwen__Qwen2.5-Coder-0.5B"]
    base = "models/Qwen__Qwen2.5-0.5B"
    density = 0.5
    scale = 1.0
    side_files_from = "models/Qwen__Qwen2.5-0.5B-Instruct"

Usage:  python scripts/merge.py configs/merges/ties_ic_d05.toml
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from tiles.config import load_config
from tiles.merge import MergeSpec, merge_models
from tiles.run import create_run, setup_logging

ROOT = Path(__file__).resolve().parent.parent


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    run_dir, meta = create_run(config_path)
    logger = setup_logging(run_dir)
    m = dict(cfg["merge"])
    spec = MergeSpec(seed=cfg["experiment"]["seed"], **m)
    out = ROOT / "models" / "merges" / cfg["experiment"]["name"]
    start = time.perf_counter()
    merge_models(spec, out)
    logger.info("merged %s -> %s in %.1fs (config_hash=%s)", spec.method, out,
                time.perf_counter() - start, meta["config_hash"][:12])
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
