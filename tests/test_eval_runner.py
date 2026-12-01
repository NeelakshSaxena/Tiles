"""Plumbing tests for the eval runner on a tiny randomly initialised model (CPU, no downloads)."""

import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class _TinyTok:
    """Character-level tokenizer stub with the methods the runner uses."""

    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<pad>"
    padding_side = "right"

    def __call__(self, text, add_special_tokens=True, return_tensors=None, padding=False):
        import torch

        if isinstance(text, str):
            return {"input_ids": [3 + (ord(c) % 60) for c in text]}
        seqs = [[3 + (ord(c) % 60) for c in t] for t in text]
        width = max(map(len, seqs))
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, s in enumerate(seqs):  # left padding
            ids[r, width - len(s):] = torch.tensor(s)
            mask[r, width - len(s):] = 1
        return _Batch(input_ids=ids, attention_mask=mask)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(48 + (int(i) % 10)) for i in ids)


class _Batch(dict):
    def to(self, device):
        return _Batch({k: v.to(device) for k, v in self.items()})


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class RunnerPlumbingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                          pad_token_id=0, eos_token_id=1, bos_token_id=2)
        cls.model = Qwen2ForCausalLM(cfg).eval()
        cls.tok = _TinyTok()

    def test_generate_preserves_order_and_length(self):
        from tiles.eval.runner import generate

        prompts = ["a", "longer prompt here", "mid one"]
        outs = generate(self.model, self.tok, prompts, max_new_tokens=5, batch_size=2)
        self.assertEqual(len(outs), 3)
        self.assertTrue(all(len(o) <= 5 for o in outs))
        # batching must not change greedy results
        solo = [generate(self.model, self.tok, [p], max_new_tokens=5, batch_size=1)[0] for p in prompts]
        self.assertEqual(outs, solo)

    def test_choice_logprobs_matches_full_sequence_scoring(self):
        import torch
        from tiles.eval.runner import choice_logprobs

        ctx, choices = "Q: x\nA:", [" yes", " no way"]
        scores = choice_logprobs(self.model, self.tok, ctx, choices)
        ctx_ids = self.tok(ctx)["input_ids"]
        for choice, score in zip(choices, scores):
            ids = torch.tensor([ctx_ids + self.tok(choice)["input_ids"]])
            lp = torch.log_softmax(self.model(input_ids=ids).logits.float(), -1)[0]
            ref = sum(lp[p - 1, ids[0, p]].item() for p in range(len(ctx_ids), ids.shape[1]))
            self.assertAlmostEqual(score, ref, places=4)


if __name__ == "__main__":
    unittest.main()
