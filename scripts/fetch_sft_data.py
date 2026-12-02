"""Download the Phase 3 fine-tuning data (~13 MB) at pinned revisions + write manifests.

Files land in data/raw/sft/<name>/ (git-ignored); manifests in data/manifests/sft__<name>.json.
Run after `. .\\scripts\\activate.ps1` with `$env:HF_HUB_OFFLINE = "0"` for this command only.
Licence and provenance notes: DECISIONS D-020.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from tiles.manifest import build_manifest, save_manifest

ROOT = Path(__file__).resolve().parent.parent

SFT_SETS = {
    "gsm8k_train": {
        "repo": "openai/gsm8k",
        "files": ["README.md", "main/train-00000-of-00001.parquet"],
        "license": "MIT",
        "notes": "Human-written solutions (Cobbe et al. 2021). Train split only; eval uses the test split.",
    },
    "hermes_fc_v1": {
        "repo": "NousResearch/hermes-function-calling-v1",
        "files": ["README.md", "func-calling-singleturn.json", "glaive-function-calling-5k.json"],
        "license": "Apache-2.0",
        "notes": "Synthetic function-calling conversations (Nous Research; glaive subset from Glaive AI, "
                 "Apache-2.0). Generator models not stated on the card: provenance risk to re-check before "
                 "any public release (CONSTRAINTS L5).",
    },
}


def main() -> None:
    api = HfApi()
    for name, spec in SFT_SETS.items():
        info = api.dataset_info(spec["repo"])
        available = {s.rfilename for s in info.siblings}
        missing = [f for f in spec["files"] if f not in available]
        if missing:
            raise SystemExit(f"{spec['repo']}: files not found {missing}; available: {sorted(available)}")
        out = ROOT / "data" / "raw" / "sft" / name
        for f in spec["files"]:
            hf_hub_download(spec["repo"], f, revision=info.sha, repo_type="dataset", local_dir=out)
        manifest = build_manifest(
            f"sft__{name}", out,
            source_url=f"https://huggingface.co/datasets/{spec['repo']}/tree/{info.sha}",
            license=spec["license"], version=info.sha, license_verified=True,
            notes="Licence read from the dataset card on 2026-12-02. " + spec["notes"],
        )
        save_manifest(manifest, ROOT / "data" / "manifests" / f"sft__{name}.json")
        print(f"{name}: {len(manifest['files'])} files, {manifest['total_bytes'] / 1e6:.1f} MB @ {info.sha[:8]}")


if __name__ == "__main__":
    main()
