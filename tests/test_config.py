import tempfile
import unittest
from pathlib import Path

from tiles.config import ConfigError, config_hash, load_config

REPO = Path(__file__).resolve().parent.parent


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text: str) -> Path:
        p = self.dir / "c.toml"
        p.write_text(text, encoding="utf-8")
        return p

    def test_example_config_loads(self):
        cfg = load_config(REPO / "configs" / "example.toml")
        self.assertEqual(cfg["experiment"]["name"], "example")

    def test_hash_ignores_key_order_and_formatting(self):
        a = load_config(self.write('[experiment]\nname = "x"\nseed = 1\n[m]\na = 1\nb = 2\n'))
        b = load_config(self.write('[m]\nb=2\na=1\n\n[experiment]\nseed=1\nname="x"\n'))
        self.assertEqual(config_hash(a), config_hash(b))

    def test_hash_changes_with_values(self):
        a = load_config(self.write('[experiment]\nname = "x"\nseed = 1\n'))
        b = load_config(self.write('[experiment]\nname = "x"\nseed = 2\n'))
        self.assertNotEqual(config_hash(a), config_hash(b))

    def test_rejects_missing_experiment(self):
        with self.assertRaises(ConfigError):
            load_config(self.write('[model]\nd = 1\n'))

    def test_rejects_missing_seed(self):
        with self.assertRaises(ConfigError):
            load_config(self.write('[experiment]\nname = "x"\n'))

    def test_rejects_bad_seed_and_name(self):
        for body in ('name = "x"\nseed = -1', 'name = "x"\nseed = true',
                     'name = "x"\nseed = "1"', 'name = "a b"\nseed = 1', 'name = ""\nseed = 1'):
            with self.subTest(body=body), self.assertRaises(ConfigError):
                load_config(self.write(f"[experiment]\n{body}\n"))

    def test_accepts_utf8_bom(self):
        p = self.dir / "bom.toml"
        p.write_bytes(b"\xef\xbb\xbf" + b'[experiment]\nname = "x"\nseed = 1\n')
        self.assertEqual(load_config(p)["experiment"]["seed"], 1)

    def test_rejects_invalid_toml(self):
        with self.assertRaises(ConfigError):
            load_config(self.write("[experiment\nname="))


if __name__ == "__main__":
    unittest.main()
