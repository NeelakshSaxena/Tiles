"""Upload a staged release folder to a Hugging Face model repo (created private by default).

Usage:  $env:HF_HUB_OFFLINE="0"; python scripts/upload_model.py release/Tiles-0.5B-v2 NeelakshSaxena/Tiles-0.5B-v2
Prints the repo URL. The repo is created private; make it public yourself in the repo settings.
"""

from __future__ import annotations

import sys

from huggingface_hub import HfApi


def main(folder: str, repo_id: str) -> None:
    api = HfApi()
    print("logged in as:", api.whoami()["name"])
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model",
                      commit_message="Tiles-0.5B v2: fine-tune of Qwen2.5-0.5B-Instruct")
    info = api.model_info(repo_id, files_metadata=True)
    print(f"https://huggingface.co/{repo_id}  private={info.private}")
    for s in info.siblings:
        print(f"  {(s.size or 0) / 1e6:9.1f} MB  {s.rfilename}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
