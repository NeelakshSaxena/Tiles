"""Upload only the model card (README.md) of a staged release folder to an existing HF model repo.

Usage:  $env:HF_HUB_OFFLINE="0"; python scripts/upload_card.py release/Tiles-0.5B-v2 NeelakshSaxena/Tiles-0.5B-v2
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi

folder, repo_id = Path(sys.argv[1]), sys.argv[2]
HfApi().upload_file(path_or_fileobj=str(folder / "README.md"), path_in_repo="README.md", repo_id=repo_id,
                    repo_type="model", commit_message="Update model card: comparison benchmarks")
print("card updated:", repo_id)
