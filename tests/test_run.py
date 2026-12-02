import json
import logging
import tempfile
import unittest
from pathlib import Path

from tiles.config import config_hash, load_config
from tiles.run import create_run, log_metrics, setup_logging, write_checkpoint_metadata

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "configs" / "example.toml"


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        logger = logging.getLogger("tiles")
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)
        self.tmp.cleanup()

    def test_create_run_writes_metadata_and_config_copy(self):
        run_dir, meta = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=REPO)
        self.assertTrue((run_dir / "config.toml").is_file())
        on_disk = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, meta)
        self.assertEqual(meta["config_hash"], config_hash(load_config(EXAMPLE)))
        self.assertEqual(meta["seed"], 1234)
        self.assertIn("commit", meta["git"])
        # copied config must hash identically to the source
        self.assertEqual(config_hash(load_config(run_dir / "config.toml")), meta["config_hash"])

    def test_two_runs_in_same_second_get_distinct_dirs(self):
        a, _ = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=REPO)
        b, _ = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=REPO)
        self.assertNotEqual(a, b)

    def test_git_unavailable_dir_reports_unknown(self):
        import os
        from unittest import mock

        # TEMP is redirected inside the project (activate.ps1), so stop git from finding the
        # project repository by walking up from the temp dir.
        with mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": str(self.dir.parent)}):
            _, meta = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=self.dir)
        self.assertEqual(meta["git"]["commit"], "UNKNOWN")

    def test_logging_writes_run_log(self):
        run_dir, _ = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=REPO)
        logger = setup_logging(run_dir)
        logger.info("hello-from-test")
        for h in logger.handlers:
            h.flush()
        self.assertIn("hello-from-test", (run_dir / "run.log").read_text(encoding="utf-8"))

    def test_setup_logging_twice_does_not_duplicate_handlers(self):
        setup_logging()
        logger = setup_logging()
        self.assertEqual(len(logger.handlers), 1)

    def test_metrics_append_jsonl(self):
        run_dir, _ = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=REPO)
        log_metrics(run_dir, 1, loss=2.5)
        log_metrics(run_dir, 2, loss=2.25)
        lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(l)["loss"] for l in lines], [2.5, 2.25])

    def test_checkpoint_metadata_sidecar(self):
        run_dir, meta = create_run(EXAMPLE, experiments_dir=self.dir, repo_dir=REPO)
        ckpt = run_dir / "step_100.safetensors"
        meta_path = write_checkpoint_metadata(ckpt, meta, step=100, tokens_seen=409600)
        self.assertEqual(meta_path.name, "step_100.safetensors.meta.json")
        side = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(side["run_id"], meta["run_id"])
        self.assertEqual(side["config_hash"], meta["config_hash"])
        self.assertEqual(side["tokens_seen"], 409600)


if __name__ == "__main__":
    unittest.main()
