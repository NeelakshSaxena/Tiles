"""Experiment configuration conventions.

Configs are TOML files under ``configs/`` (read with the stdlib ``tomllib``).
Every config must contain an ``[experiment]`` table with ``name`` and ``seed``.
Everything else is free-form until a later phase needs structure.

A config is identified by ``config_hash``: a SHA-256 of its canonical JSON form,
so two configs with the same values (regardless of key order or formatting)
get the same hash. Run metadata and checkpoint metadata record this hash.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

REQUIRED_EXPERIMENT_KEYS = ("name", "seed")


class ConfigError(ValueError):
    """Raised when a config file is missing required fields or is malformed."""


def validate_config(config: dict[str, Any]) -> None:
    experiment = config.get("experiment")
    if not isinstance(experiment, dict):
        raise ConfigError("config must contain an [experiment] table")
    missing = [k for k in REQUIRED_EXPERIMENT_KEYS if k not in experiment]
    if missing:
        raise ConfigError(f"[experiment] is missing required keys: {missing}")
    name = experiment["name"]
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ConfigError("experiment.name must be a non-empty string of letters, digits, '-' or '_'")
    seed = experiment["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("experiment.seed must be a non-negative integer")


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        # utf-8-sig: Windows PowerShell 5.1 writes a BOM with -Encoding utf8, which tomllib rejects
        config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from e
    validate_config(config)
    return config


def canonical_json(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
