"""Run directories, experiment metadata, logging and checkpoint metadata.

Layout of one run (all git-ignored)::

    experiments/<YYYYmmdd-HHMMSS>_<name>/
        config.toml        exact copy of the config used
        metadata.json      who/what/where: git commit, dirty flag, config hash, seed, env
        run.log            human-readable log (also echoed to the console)
        metrics.jsonl      one JSON object per line, appended with log_metrics()
        checkpoints/       written by later phases; each checkpoint gets a .meta.json

Nothing here trains anything; it only records enough to reproduce a run.
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tiles.config import config_hash, load_config

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
METADATA_SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_state(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Return commit hash and dirty flag, or UNKNOWN values if git is unavailable."""

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit or "UNKNOWN",
        "dirty": None if status is None else bool(status),
    }


def environment_summary() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
    }


def create_run(
    config_path: str | Path,
    experiments_dir: str | Path = "experiments",
    repo_dir: str | Path = ".",
) -> tuple[Path, dict[str, Any]]:
    """Create a run directory, copy the config and write metadata.json."""
    config_path = Path(config_path)
    config = load_config(config_path)
    name = config["experiment"]["name"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(experiments_dir) / f"{stamp}_{name}"
    suffix = 1
    while run_dir.exists():  # two runs started in the same second
        run_dir = Path(experiments_dir) / f"{stamp}_{name}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    shutil.copyfile(config_path, run_dir / "config.toml")

    metadata = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "experiment": name,
        "seed": config["experiment"]["seed"],
        "config_hash": config_hash(config),
        "config_source": str(config_path),
        "created_utc": _utc_now(),
        "git": git_state(repo_dir),
        "environment": environment_summary(),
        "status": "created",
    }
    write_json(run_dir / "metadata.json", metadata)
    return run_dir, metadata


def setup_logging(run_dir: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure the 'tiles' logger: console always, plus <run_dir>/run.log if given."""
    logger = logging.getLogger("tiles")
    logger.setLevel(level)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    if run_dir is not None:
        file_handler = logging.FileHandler(Path(run_dir) / "run.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def log_metrics(run_dir: str | Path, step: int, **metrics: float) -> None:
    """Append one metrics record to <run_dir>/metrics.jsonl."""
    record = {"step": step, "time_utc": _utc_now(), **metrics}
    with (Path(run_dir) / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def write_checkpoint_metadata(
    checkpoint_path: str | Path,
    run_metadata: dict[str, Any],
    step: int,
    tokens_seen: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write <checkpoint>.meta.json next to a checkpoint file.

    The checkpoint itself is written by the trainer (later phase). This sidecar
    makes every checkpoint traceable to its run, config, seed and git commit.
    """
    checkpoint_path = Path(checkpoint_path)
    meta = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "checkpoint": checkpoint_path.name,
        "run_id": run_metadata["run_id"],
        "config_hash": run_metadata["config_hash"],
        "seed": run_metadata["seed"],
        "git_commit": run_metadata["git"]["commit"],
        "step": step,
        "tokens_seen": tokens_seen,
        "created_utc": _utc_now(),
        "extra": extra or {},
    }
    meta_path = checkpoint_path.with_name(checkpoint_path.name + ".meta.json")
    write_json(meta_path, meta)
    return meta_path


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    """Write JSON atomically (temp file then replace) so a crash never leaves half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
