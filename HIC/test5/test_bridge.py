import unittest
import json
import numpy as np
from bridge import asof_features, mechanism_cues, attach_for_research


class FixedPoint(unittest.TestCase):
    def setUp(self):
        r = dict(
            entity="one",
            frequency="daily",
            horizon=48,
            forecast_origin="2004-01-01",
            history_end="2003-12-31",
            history_available_at="2004-01-01",
            dataset="Environment",
            case_id="Q",
        )
        self.q = r
        self.values = [20.0 + i % 7 for i in range(96)]
        rows = [
            dict(
                r,
                case_id=str(i),
                point="p" + str(i),
                forecast_origin=f"200{i}-01-01",
                target_end=f"200{i}-03-01",
                label_available_at=f"200{i}-05-01",
            )
            for i in (1, 2, 3, 4)
        ]
        a = np.eye(4, 1024)
        self.bank = rows, np.arange(4 * 18).reshape(4, 18), a
        self.vec = a[0]

    def ctx(self, p):
        return asof_features(self.q, self.values, self.vec, self.bank, fixed_point=p)

    def test_explicit_source_even_when_not_first(self):
        z = self.ctx("p2")
        self.assertEqual(z["point"], "p2")
        self.assertEqual(z["relations"]["semantic"]["sources"], ["p2"])
        self.assertEqual(z["relations"]["time"]["sources"], ["p3"])
        self.assertGreater(z["rank_in_rebuilt_bank"], 1)
        self.assertTrue(z["relations"]["semantic"]["mean_edge_attr"][2] < 0)

    def test_do_not_substitute_unknown_or_ineligible(self):
        for name in ["p4", "unknown"]:
            z = self.ctx(name)
            self.assertEqual(z["status"], "unavailable")
            self.assertIsNone(mechanism_cues(z))
            self.assertEqual(attach_for_research({"case_id": "4"}, z), {"case_id": "4"})

    def test_late_history(self):
        self.q["history_available_at"] = "2004-01-02"
        with self.assertRaises(ValueError):
            self.ctx("p1")

    def test_preserves_note_and_blocks_wrong_case(self):
        memory = {"case_id": "1", "correction": '{"reflection":"keep"}'}
        a = attach_for_research(memory, self.ctx("p1"))
        body = json.loads(a["correction"])
        self.assertEqual(memory["correction"], '{"reflection":"keep"}')
        self.assertEqual(body["reflection"], "keep")
        self.assertIn("graph_context", body)
        self.assertNotIn("case_id", json.dumps(body["graph_context"]))
        with self.assertRaises(ValueError):
            attach_for_research(memory, self.ctx("p2"))

    def test_frozen_bank_excludes_maturing_history(self):
        z = asof_features(
            self.q, self.values, self.vec, self.bank, fixed_point="p1", bank_before="2002-03-01"
        )
        self.assertEqual(z["relations"]["time"]["sources"], ["p1"])


if __name__ == "__main__":
    unittest.main()
