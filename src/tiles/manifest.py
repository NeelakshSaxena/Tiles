"""Dataset manifest conventions.

Every dataset that enters ``data/raw`` or ``data/processed`` gets a manifest in
``data/manifests/<dataset>.json``. Data files are git-ignored; manifests are
committed, so the repository always records *what* data was used, *where it came
from*, *under which license*, and the exact bytes (SHA-256) of each file.

Required fields: name, version, source_url, license, license_verified,
retrieved_utc, files[]. ``license_verified`` must be set by a human after
reading the license; a dataset with ``license_verified: false`` must not be used
for training.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
REQUIRED_FIELDS = (
    "schema_version",
    "name",
    "version",
    "source_url",
    "license",
    "license_verified",
    "retrieved_utc",
    "files",
)
_CHUNK = 1 << 20


class ManifestError(ValueError):
    """Raised when a manifest is malformed or files do not match it."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    name: str,
    data_dir: str | Path,
    source_url: str,
    license: str,
    version: str = "1",
    license_verified: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """Hash every file under data_dir (sorted, relative POSIX paths) into a manifest."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise ManifestError(f"{data_dir} is not a directory")
    files = [
        {
            "path": p.relative_to(data_dir).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in sorted(data_dir.rglob("*"))
        # skip hidden files/dirs (.gitkeep, .gitattributes, the .cache/ metadata that
        # huggingface_hub writes into download folders): not content, and they change.
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(data_dir).parts)
    ]
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "name": name,
        "version": version,
        "source_url": source_url,
        "license": license,
        "license_verified": license_verified,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": notes,
        "total_bytes": sum(f["bytes"] for f in files),
        "files": files,
    }


def validate_manifest(manifest: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in manifest]
    if missing:
        raise ManifestError(f"manifest missing fields: {missing}")
    if not isinstance(manifest["files"], list):
        raise ManifestError("manifest 'files' must be a list")
    for entry in manifest["files"]:
        for key in ("path", "bytes", "sha256"):
            if key not in entry:
                raise ManifestError(f"file entry missing '{key}': {entry}")
        if Path(entry["path"]).is_absolute() or ".." in Path(entry["path"]).parts:
            raise ManifestError(f"file path must be relative and inside the dataset: {entry['path']}")


def verify_manifest(manifest: dict[str, Any], data_dir: str | Path) -> list[str]:
    """Return a list of problems (empty list means the data matches the manifest)."""
    validate_manifest(manifest)
    data_dir = Path(data_dir)
    problems = []
    for entry in manifest["files"]:
        p = data_dir / entry["path"]
        if not p.is_file():
            problems.append(f"missing: {entry['path']}")
        elif p.stat().st_size != entry["bytes"]:
            problems.append(f"size mismatch: {entry['path']}")
        elif sha256_file(p) != entry["sha256"]:
            problems.append(f"hash mismatch: {entry['path']}")
    return problems


def save_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    validate_manifest(manifest)
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest
