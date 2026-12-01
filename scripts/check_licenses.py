"""Fetch only the LICENSE file and file listing of model repos (a few KB each) for review.

Writes models/<repo>/LICENSE and prints the file list with sizes, so the licence can be read
and the download size known *before* any weights are fetched.

Usage:  python scripts/check_licenses.py Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-0.5B-Instruct
Run after `. .\\scripts\\activate.ps1` so caches stay inside the project.
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main(repos: list[str]) -> None:
    api = HfApi()
    for repo in repos:
        info = api.model_info(repo, files_metadata=True)
        files = [(s.rfilename, s.size or 0) for s in info.siblings]
        total = sum(size for _, size in files)
        print(f"\n== {repo} @ {info.sha}  ({total / 1e9:.2f} GB, {len(files)} files)")
        for name, size in files:
            print(f"   {size / 1e6:10.1f} MB  {name}")
        lic = next((n for n, _ in files if n.upper().startswith("LICENSE")), None)
        if lic is None:
            print("   !! no LICENSE file in repo")
            continue
        out = MODELS_DIR / repo.replace("/", "__")
        path = hf_hub_download(repo, lic, revision=info.sha, local_dir=out)
        print(f"   licence file saved: {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
