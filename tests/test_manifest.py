import tempfile
import unittest
from pathlib import Path

from tiles.manifest import (
    ManifestError,
    build_manifest,
    load_manifest,
    save_manifest,
    validate_manifest,
    verify_manifest,
)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data = root / "ds"
        (self.data / "sub").mkdir(parents=True)
        (self.data / "a.txt").write_text("alpha", encoding="utf-8")
        (self.data / "sub" / "b.txt").write_text("beta", encoding="utf-8")
        (self.data / ".gitkeep").write_text("", encoding="utf-8")
        (self.data / ".cache").mkdir()
        (self.data / ".cache" / "meta.lock").write_text("x", encoding="utf-8")
        self.out = root / "ds.json"

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return build_manifest("ds", self.data, "https://example.invalid/ds", "CC-BY-4.0")

    def test_build_lists_files_with_posix_paths_and_skips_gitkeep(self):
        m = self.build()
        self.assertEqual([f["path"] for f in m["files"]], ["a.txt", "sub/b.txt"])
        self.assertEqual(m["total_bytes"], 9)
        self.assertFalse(m["license_verified"])

    def test_roundtrip_and_verify_clean(self):
        save_manifest(self.build(), self.out)
        self.assertEqual(verify_manifest(load_manifest(self.out), self.data), [])

    def test_verify_detects_modification_and_missing(self):
        m = self.build()
        (self.data / "a.txt").write_text("ALPHA", encoding="utf-8")  # same size, different bytes
        (self.data / "sub" / "b.txt").unlink()
        problems = verify_manifest(m, self.data)
        self.assertIn("hash mismatch: a.txt", problems)
        self.assertIn("missing: sub/b.txt", problems)

    def test_validate_rejects_missing_fields_and_escaping_paths(self):
        m = self.build()
        del m["license"]
        with self.assertRaises(ManifestError):
            validate_manifest(m)
        m = self.build()
        m["files"].append({"path": "../outside.txt", "bytes": 1, "sha256": "0"})
        with self.assertRaises(ManifestError):
            validate_manifest(m)

    def test_build_rejects_non_directory(self):
        with self.assertRaises(ManifestError):
            build_manifest("x", self.data / "a.txt", "u", "l")


if __name__ == "__main__":
    unittest.main()
