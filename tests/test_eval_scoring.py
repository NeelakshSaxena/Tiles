import unittest

from tiles.eval.scoring import (
    bfcl_simple_correct,
    gsm8k_extract,
    gsm8k_reference,
    parse_function_calls,
    pick_choice,
)
from tiles.eval.tasks import DEV_SIZE, TEST_SIZE, split_ids

SCHEMA = {"name": "calc_area", "parameters": {"type": "dict", "required": ["base", "height"],
                                               "properties": {"base": {}, "height": {}, "unit": {}}}}
GT = [{"calc_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]


class Gsm8kTests(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(gsm8k_reference("steps...\n#### 1,234"), "1234")

    def test_extract_prefers_answer_phrase_over_last_number(self):
        self.assertEqual(gsm8k_extract("The answer is 42. Check: 42 + 1 = 43"), "42")

    def test_extract_variants(self):
        self.assertEqual(gsm8k_extract("so $1,200.00"), "1200")
        self.assertEqual(gsm8k_extract(r"\boxed{7}"), "7")
        self.assertEqual(gsm8k_extract("#### -3"), "-3")
        self.assertEqual(gsm8k_extract("0.5 of it"), "0.5")
        self.assertIsNone(gsm8k_extract("no numbers"))


class BfclTests(unittest.TestCase):
    def test_parse_python_and_json_forms(self):
        expected = [("calc_area", {"base": 10, "height": 5})]
        for text in ("[calc_area(base=10, height=5)]", "calc_area(base=10, height=5)",
                     "```python\ncalc_area(base=10, height=5)\n```",
                     '{"name": "calc_area", "arguments": {"base": 10, "height": 5}}',
                     '<tool_call>\n{"name": "calc_area", "arguments": "{\\"base\\": 10, \\"height\\": 5}"}\n</tool_call>'):
            with self.subTest(text=text):
                self.assertEqual(parse_function_calls(text), expected)

    def test_parse_dotted_name_and_garbage(self):
        self.assertEqual(parse_function_calls("math.factorial(number=5)"), [("math.factorial", {"number": 5})])
        self.assertIsNone(parse_function_calls("I would call calc_area"))
        self.assertIsNone(parse_function_calls("calc_area(10, 5)"))  # positional args not allowed

    def test_correctness_rules(self):
        ok = lambda s: bfcl_simple_correct(parse_function_calls(s), GT, SCHEMA)
        self.assertTrue(ok("calc_area(base=10, height=5)"))
        self.assertTrue(ok("calc_area(base=10.0, height=5, unit='Units')"))  # numeric + lenient string
        self.assertFalse(ok("calc_area(base=10)"))                            # missing required
        self.assertFalse(ok("calc_area(base=11, height=5)"))                  # wrong value
        self.assertFalse(ok("calc_area(base=10, height=5, color='red')"))     # unknown arg
        self.assertFalse(ok("other(base=10, height=5)"))                      # wrong function
        self.assertFalse(ok("[calc_area(base=10, height=5), calc_area(base=10, height=5)]"))
        self.assertFalse(bfcl_simple_correct(None, GT, SCHEMA))


class ChoiceAndSplitTests(unittest.TestCase):
    def test_pick_choice(self):
        self.assertEqual(pick_choice([-5.0, -3.0, -4.0]), 1)
        self.assertEqual(pick_choice([-10.0, -3.0], lengths=[20, 2]), 0)  # per-char normalisation

    def test_split_is_deterministic_disjoint_and_sized(self):
        ids = [f"x{i}" for i in range(500)]
        dev, test = split_ids(ids, "dev"), split_ids(list(reversed(ids)), "test")
        self.assertEqual((len(dev), len(test)), (DEV_SIZE, TEST_SIZE))
        self.assertFalse(set(dev) & set(test))
        self.assertEqual(dev, split_ids(ids, "dev"))

    def test_split_rejects_small_or_unknown(self):
        with self.assertRaises(ValueError):
            split_ids(["a"], "dev")
        with self.assertRaises(ValueError):
            split_ids([str(i) for i in range(500)], "train")


if __name__ == "__main__":
    unittest.main()
