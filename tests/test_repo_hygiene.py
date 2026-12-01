"""Checks that the scaffold and git exclusions stay sensible."""

import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "README.md", "ROADMAP.md", "RESEARCH_LOG.md", "DECISIONS.md", "CONSTRAINTS.md",
    "CONTRIBUTING.md", "pyproject.toml", ".gitignore",
    "docs/research/environment_report.md", "docs/research/compute_feasibility.md",
    "docs/conventions.md",
]
MUST_BE_IGNORED = [
    "venv/Scripts/python.exe", "data/raw/x.jsonl", "data/processed/x.bin",
    "checkpoints/step_1.safetensors", "logs/x.log", "experiments/run/metadata.json",
    "model.gguf", ".env", ".cache/pip/x",
]
MUST_BE_TRACKED = [
    "data/manifests/x.json", "configs/example.toml", "src/tiles/run.py",
    "data/raw/.gitkeep", "checkpoints/.gitkeep",
]


class RepoHygieneTests(unittest.TestCase):
    def test_required_files_exist(self):
        missing = [f for f in REQUIRED_FILES if not (REPO / f).is_file()]
        self.assertEqual(missing, [])

    @unittest.skipUnless(shutil.which("git") and (REPO / ".git").exists(), "needs git repo")
    def test_gitignore_rules(self):
        def ignored(path: str) -> bool:
            r = subprocess.run(["git", "check-ignore", "--no-index", "-q", path], cwd=REPO)
            return r.returncode == 0

        self.assertEqual([p for p in MUST_BE_IGNORED if not ignored(p)], [])
        self.assertEqual([p for p in MUST_BE_TRACKED if ignored(p)], [])


if __name__ == "__main__":
    unittest.main()
