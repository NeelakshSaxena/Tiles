import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None


@unittest.skipUnless(HAVE_TORCH, "needs torch + safetensors")
class MergeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        torch.manual_seed(0)
        self.base = {"w": torch.randn(8, 8), "b": torch.randn(8)}
        self.tau_a = {"w": torch.randn(8, 8) * 0.1, "b": torch.randn(8) * 0.1}
        self.tau_b = {"w": torch.randn(8, 8) * 0.1, "b": torch.randn(8) * 0.1}
        self.dirs = {}
        for name, tensors in {
            "base": self.base,
            "a": {k: self.base[k] + self.tau_a[k] for k in self.base},
            "b": {k: self.base[k] + self.tau_b[k] for k in self.base},
        }.items():
            d = root / name
            d.mkdir()
            save_file({k: v.to(torch.bfloat16) for k, v in tensors.items()}, str(d / "model.safetensors"))
            (d / "config.json").write_text(json.dumps({"name": name}), encoding="utf-8")
            self.dirs[name] = str(d)
        self.out = root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def load(self):
        from safetensors.torch import load_file
        return load_file(str(self.out / "model.safetensors"))

    def bf16(self, t):
        return t.to(self.torch.bfloat16).float()

    def test_linear_of_identical_models_is_identity(self):
        from tiles.merge import MergeSpec, merge_models

        merge_models(MergeSpec("linear", [self.dirs["a"], self.dirs["a"]], weights=[0.3, 0.7]), self.out)
        merged = self.load()
        self.assertTrue(self.torch.allclose(merged["w"].float(), self.bf16(self.base["w"] + self.tau_a["w"]), atol=1e-2))
        self.assertEqual(merged["w"].dtype, self.torch.bfloat16)
        self.assertEqual(json.loads((self.out / "config.json").read_text())["name"], "a")
        self.assertTrue((self.out / "merge_spec.json").exists())

    def test_task_arithmetic_adds_task_vectors(self):
        from tiles.merge import MergeSpec, merge_models

        spec = MergeSpec("task_arithmetic", [self.dirs["a"], self.dirs["b"]], base=self.dirs["base"], scale=1.0)
        merge_models(spec, self.out)
        expected = self.base["w"] + self.tau_a["w"] + self.tau_b["w"]
        self.assertTrue(self.torch.allclose(self.load()["w"].float(), expected, atol=3e-2))

    def test_ties_density_one_equals_sign_agreement_mean(self):
        from tiles.merge import ties_combine

        t = self.torch.tensor
        out = ties_combine([t([1.0, -2.0, 3.0]), t([3.0, 1.0, 0.0])], [1.0, 1.0])
        # entry0 both +: mean 2; entry1 sum −1 → keep only −2; entry2 only non-zero 3
        self.assertTrue(self.torch.equal(out, t([2.0, -2.0, 3.0])))

    def test_trim_keeps_top_fraction(self):
        from tiles.merge import trim

        out = trim(self.torch.tensor([0.1, -5.0, 0.2, 4.0]), density=0.5)
        self.assertTrue(self.torch.equal(out, self.torch.tensor([0.0, -5.0, 0.0, 4.0])))

    def test_dare_is_seeded_and_unbiased_in_expectation(self):
        from tiles.merge import dare

        tau = self.torch.ones(200_000)
        g1, g2 = self.torch.Generator().manual_seed(1), self.torch.Generator().manual_seed(1)
        a, b = dare(tau, 0.3, g1), dare(tau, 0.3, g2)
        self.assertTrue(self.torch.equal(a, b))
        self.assertAlmostEqual(a.mean().item(), 1.0, delta=0.02)

    def test_slerp_endpoints(self):
        from tiles.merge import slerp

        a, b = self.torch.randn(16), self.torch.randn(16)
        self.assertTrue(self.torch.allclose(slerp(a, b, 0.0), a, atol=1e-5))
        self.assertTrue(self.torch.allclose(slerp(a, b, 1.0), b, atol=1e-5))

    def test_chunked_merge_equals_unchunked(self):
        import tiles.merge as M
        from safetensors.torch import load_file

        for method, extra in (("ties", {"density": 0.5}), ("slerp", {}), ("task_arithmetic", {})):
            with self.subTest(method=method):
                models = [self.dirs["a"], self.dirs["b"]]
                spec = M.MergeSpec(method, models, base=None if method == "slerp" else self.dirs["base"], **extra)
                old = M.CHUNK_ENTRIES
                try:
                    M.CHUNK_ENTRIES = 1 << 30
                    M.merge_models(spec, self.out / "whole", device="cpu")
                    M.CHUNK_ENTRIES = 16  # 2 rows of 8 per chunk
                    M.merge_models(spec, self.out / "chunked", device="cpu")
                finally:
                    M.CHUNK_ENTRIES = old
                a = load_file(str(self.out / "whole" / "model.safetensors"))
                b = load_file(str(self.out / "chunked" / "model.safetensors"))
                for k in a:
                    self.assertTrue(self.torch.equal(a[k], b[k]), k)

    def test_validation(self):
        from tiles.merge import MergeSpec

        for bad in (MergeSpec("nope", ["x"]), MergeSpec("slerp", ["x"]), MergeSpec("ties", ["x", "y"]),
                    MergeSpec("linear", ["x"], weights=[1, 2]), MergeSpec("ties", ["x"], base="b", density=0)):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                bad.validate()


if __name__ == "__main__":
    unittest.main()
