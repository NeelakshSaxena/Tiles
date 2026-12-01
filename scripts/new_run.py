"""Create a run directory for a config: seed, metadata.json, config copy, run.log.

This is the entry point every future training/eval script starts with. In Phase 0
it trains nothing; it only proves the conventions work end to end.

Usage:  venv\\Scripts\\python scripts\\new_run.py configs\\example.toml
"""

from __future__ import annotations

import argparse

from tiles.run import create_run, setup_logging
from tiles.seeding import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--experiments-dir", default="experiments")
    args = parser.parse_args()

    run_dir, meta = create_run(args.config, experiments_dir=args.experiments_dir)
    logger = setup_logging(run_dir)
    seeded = set_seed(meta["seed"])
    logger.info("run %s created (config_hash=%s)", meta["run_id"], meta["config_hash"][:12])
    logger.info("git commit=%s dirty=%s", meta["git"]["commit"], meta["git"]["dirty"])
    logger.info("seeded RNGs: %s", seeded)
    print(run_dir)


if __name__ == "__main__":
    main()
