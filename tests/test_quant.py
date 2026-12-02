import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class QuantTests(unittest.TestCase):
    def test_error_bounds_and_levels(self):
        import torch
        from tiles.quant import fake_quant

        torch.manual_seed(0)
        w = torch.randn(4, 64)
        for fmt, levels in (("q8_0", 255), ("q4_0", 16)):
            q = fake_quant(w, fmt)
            block = w.reshape(4, 2, 32)
            step = block.abs().amax(-1, keepdim=True) / (127 if fmt == "q8_0" else 7)
            err = (q.reshape(4, 2, 32) - block).abs()
            self.assertTrue(bool((err <= step / 2 + 1e-3).all()), fmt)
            # each block uses at most `levels` distinct values
            self.assertLessEqual(q.reshape(4, 2, 32)[0, 0].unique().numel(), levels)

    def test_q4_worse_than_q8(self):
        import torch
        from tiles.quant import fake_quant

        w = torch.randn(16, 128)
        e8 = (fake_quant(w, "q8_0") - w).pow(2).mean()
        e4 = (fake_quant(w, "q4_0") - w).pow(2).mean()
        self.assertLess(e8, e4)

    def test_quantize_model_skips_1d_and_ties(self):
        import torch
        from tiles.quant import quantize_model_

        emb = torch.nn.Embedding(10, 32)
        model = torch.nn.ModuleDict({"emb": emb, "norm": torch.nn.LayerNorm(32)})
        head = torch.nn.Linear(32, 10, bias=False)
        head.weight = emb.weight  # tied: counted once
        model["head"] = head
        stats = quantize_model_(model, "q4_0")
        self.assertEqual(stats["quantized_params"], 320)
        self.assertEqual(stats["full_precision_params"], 64)


if __name__ == "__main__":
    unittest.main()
