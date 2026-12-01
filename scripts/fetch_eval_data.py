"""Download the pre-registered evaluation sets (a few MB) at pinned revisions + write manifests.

Files land in data/raw/eval/<name>/ (git-ignored); manifests in data/manifests/eval__<name>.json.
Run after `. .\\scripts\\activate.ps1` with `$env:HF_HUB_OFFLINE = "0"` for this command only.
Licences were checked on each dataset card on 2026-12-02 (see docs/eval/PREREGISTRATION.md).
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

from tiles.manifest import build_manifest, save_manifest

ROOT = Path(__file__).resolve().parent.parent

EVAL_SETS = {
    "gsm8k": {
        "repo": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "files": ["README.md", "main/test-00000-of-00001.parquet"],
        "license": "MIT",
    },
    "arc_challenge": {
        "repo": "allenai/ai2_arc",
        "revision": "210d026faf9955653af8916fad021475a3f00453",
        "files": ["README.md", "ARC-Challenge/test-00000-of-00001.parquet"],
        "license": "CC-BY-SA-4.0",
    },
    "bfcl_simple": {
        "repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "files": ["README.md", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"],
        "license": "Apache-2.0",
    },
}


def main() -> None:
    for name, spec in EVAL_SETS.items():
        out = ROOT / "data" / "raw" / "eval" / name
        for f in spec["files"]:
            hf_hub_download(spec["repo"], f, revision=spec["revision"], repo_type="dataset", local_dir=out)
        manifest = build_manifest(
            f"eval__{name}", out,
            source_url=f"https://huggingface.co/datasets/{spec['repo']}/tree/{spec['revision']}",
            license=spec["license"], version=spec["revision"], license_verified=True,
            notes="Evaluation only, never training. Licence read from the dataset card on 2026-12-02.",
        )
        save_manifest(manifest, ROOT / "data" / "manifests" / f"eval__{name}.json")
        print(f"{name}: {len(manifest['files'])} files, {manifest['total_bytes'] / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
