import unittest
import numpy as np

from memory import keep_revision, top1


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.vectors = np.eye(4, 1024)
        self.bank = [
            dict(id=f"m{i}", available=day, target_end="2000-01-01", dataset=ds)
            for i, (day, ds) in enumerate(
                [(None, "A"), ("2000-01-03", "A"), ("2000-01-02", "B"), ("2000-01-02", "A")]
            )
        ]

    def search(self, q, origin="2000-01-03"):
        return top1(q, origin, self.bank, self.vectors)

    def test_strict_cutoff_and_ties(self):
        # Undated and same-day points have stronger similarity, but cannot be used.
        result = self.search(self.vectors[0] + self.vectors[1])
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["source"]["id"], "m2")
        self.assertEqual(result["cosine"], result["runner_up"])
        self.bank[2]["target_end"] = "2000-01-03"
        self.assertEqual(self.search(self.vectors[2])["source"]["id"], "m3")

    def test_no_implicit_fallback(self):
        with self.assertRaises(ValueError):
            self.search(self.vectors[0], "2000-01-02")
        for invalid in (np.zeros(1024), np.ones(384), np.full(1024, np.nan)):
            with self.assertRaises(ValueError):
                self.search(invalid)

    def test_revision_threshold(self):
        self.assertTrue(keep_revision(1e-12, 0))
        self.assertFalse(keep_revision(1e-13, 0))
        self.assertFalse(keep_revision(1, 1))
        self.assertFalse(keep_revision(1, 2))
        with self.assertRaises(ValueError):
            keep_revision(1, np.nan)
