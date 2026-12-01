import random
import unittest

from tiles.seeding import derive_seed, set_seed


class SeedingTests(unittest.TestCase):
    def test_python_rng_is_reproducible(self):
        set_seed(42)
        a = [random.random() for _ in range(5)]
        set_seed(42)
        b = [random.random() for _ in range(5)]
        self.assertEqual(a, b)

    def test_different_seeds_differ(self):
        set_seed(1)
        a = random.random()
        set_seed(2)
        self.assertNotEqual(a, random.random())

    def test_reports_python_seeded(self):
        self.assertTrue(set_seed(0)["python"])

    def test_rejects_out_of_range(self):
        for bad in (-1, 2**32):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                set_seed(bad)

    def test_derive_seed_is_stable_and_label_dependent(self):
        self.assertEqual(derive_seed(7, "data"), derive_seed(7, "data"))
        self.assertNotEqual(derive_seed(7, "data"), derive_seed(7, "init"))
        self.assertNotEqual(derive_seed(7, "data"), derive_seed(8, "data"))
        self.assertTrue(0 <= derive_seed(7, "data") < 2**32)


if __name__ == "__main__":
    unittest.main()
