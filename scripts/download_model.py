"""Download one model repo at a pinned revision into models/<owner>__<name>/ and write its manifest.

Only run after the licence has been read (CONSTRAINTS L6) and the download approved.
Run after `. .\\scripts\\activate.ps1` so every cache and temp file stays inside the project.

Usage:
  python scripts/download_model.py Qwen/Qwen2.5-0.5B --revision <sha> --license Apache-2.0 \
      --license-verified --notes "LICENSE read 2026-12-02: ..."
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from tiles.manifest import build_manifest, save_manifest

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("repo")
    p.add_argument("--revision", required=True, help="exact commit sha (no branches: reproducibility)")
    p.add_argument("--license", required=True)
    p.add_argument("--license-verified", action="store_true")
    p.add_argument("--notes", default="")
    p.add_argument("--include", nargs="*", help="glob patterns to download (default: everything, incl. onnx variants)")
    args = p.parse_args()

    name = args.repo.replace("/", "__")
    out = ROOT / "models" / name
    snapshot_download(args.repo, revision=args.revision, local_dir=out, allow_patterns=args.include)
    manifest = build_manifest(
        name,
        out,
        source_url=f"https://huggingface.co/{args.repo}/tree/{args.revision}",
        license=args.license,
        version=args.revision,
        license_verified=args.license_verified,
        notes=args.notes,
    )
    save_manifest(manifest, ROOT / "data" / "manifests" / f"{name}.json")
    print(f"{args.repo}: {len(manifest['files'])} files, {manifest['total_bytes'] / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
