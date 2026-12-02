import importlib.util
import unittest
from pathlib import Path

HAVE_TORCH = importlib.util.find_spec("torch") is not None
QWEN_TOK = Path(__file__).resolve().parent.parent / "models" / "Qwen__Qwen2.5-0.5B-Instruct"

GSM_ROW = {"question": "Tom has 3 apples and buys 4. How many?",
           "answer": "He has 3+4=<<3+4=7>>7 apples.\n#### 7"}
HERMES = {
    "conversations": [
        {"from": "system", "value": 'signatures within <tools> </tools> XML tags.\n<tools>\n[{"type": "function", "function": {"name": "f", '
                                    '"parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]\n</tools>'},
        {"from": "human", "value": "Call f with 2"},
        {"from": "gpt", "value": '<tool_call>\n{"name": "f", "arguments": {"a": 2}}\n</tool_call>'},
    ]
}


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class SftDataTests(unittest.TestCase):
    def test_gsm8k_format(self):
        from tiles.sft import gsm8k_examples

        chat = gsm8k_examples([GSM_ROW])[0]
        self.assertEqual(chat[1]["content"], "He has 3+4=7 apples.\nThe answer is 7.")
        self.assertIn("Problem: Tom has 3 apples", chat[0]["content"])

    def test_hermes_to_eval_call_format_and_parseable(self):
        from tiles.eval.scoring import parse_function_calls
        from tiles.sft import hermes_examples

        chat = hermes_examples([HERMES])[0]
        self.assertEqual(chat[2]["content"], "[f(a=2)]")
        self.assertEqual(parse_function_calls(chat[2]["content"]), [("f", {"a": 2})])
        self.assertIn('"name": "f"', chat[0]["content"])

    def test_hermes_skips_banned_and_multi_call(self):
        from tiles.sft import hermes_examples

        self.assertEqual(hermes_examples([HERMES], banned_questions={"call f with 2"}), [])
        multi = {"conversations": HERMES["conversations"][:2] + [
            {"from": "gpt", "value": HERMES["conversations"][2]["value"] * 2}]}
        self.assertEqual(hermes_examples([multi]), [])

    @unittest.skipUnless((QWEN_TOK / "tokenizer.json").exists(), "needs local Qwen tokenizer")
    def test_encode_chat_masks_prompt(self):
        from transformers import AutoTokenizer
        from tiles.sft import IGNORE, encode_chat

        tok = AutoTokenizer.from_pretrained(QWEN_TOK)
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "The answer is 7."}]
        ids, labels = encode_chat(tok, msgs, max_len=256)
        trained = tok.decode([i for i, y in zip(ids, labels) if y != IGNORE])
        self.assertTrue(trained.startswith("The answer is 7."))
        self.assertIn("<|im_end|>", trained)
        self.assertNotIn("hi", trained.replace("The answer", ""))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class SftLossTests(unittest.TestCase):
    def test_chunked_ce_matches_full_and_gradients(self):
        import torch
        import torch.nn.functional as F
        from tiles.sft import IGNORE, chunked_ce

        torch.manual_seed(0)
        h = torch.randn(37, 16, requires_grad=True)
        w = torch.randn(50, 16, requires_grad=True)
        y = torch.randint(0, 50, (37,))
        y[:5] = IGNORE
        loss = chunked_ce(h, w, y, chunk=8)
        ref = F.cross_entropy(h @ w.T, y, ignore_index=IGNORE)
        self.assertAlmostEqual(loss.item(), ref.item(), places=5)
        g1 = torch.autograd.grad(loss, [h, w])
        g2 = torch.autograd.grad(ref, [h, w])
        for a, b in zip(g1, g2):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_lr_schedule(self):
        from tiles.sft import lr_factor

        self.assertAlmostEqual(lr_factor(0, 100, 10), 0.1)
        self.assertAlmostEqual(lr_factor(9, 100, 10), 1.0)
        self.assertAlmostEqual(lr_factor(100, 100, 10), 0.1)

    def test_epoch_order_deterministic(self):
        from tiles.sft import batches, epoch_order

        self.assertEqual(epoch_order(10, 1, 0), epoch_order(10, 1, 0))
        self.assertNotEqual(epoch_order(10, 1, 0), epoch_order(10, 1, 1))
        self.assertEqual([len(b) for b in batches(list(range(10)), 4)], [4, 4])


if __name__ == "__main__":
    unittest.main()
