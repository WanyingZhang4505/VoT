import unittest
from features import cohort, signals, banks, choose_sources, graph_for_fold, POLICIES, SEEDS, CONFIG
import numpy as np
from train import blocks, matrix, run_seed, standardize


class TestPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.co = cohort()
        cls.fold = cls.co["folds"][0]
        cls.rows = cls.co["rows"]
        cls.x = cls.co["x"]

    def test_training_only(self):
        self.assertEqual(len(self.rows), 750)
        self.assertEqual(len({(r["dataset"], r["forecast_origin"]) for r in self.rows}), 419)
        self.assertEqual(sum(r["dataset"] == "Traffic" for r in self.rows), 217)

    def test_purge_same_origin(self):
        seen = set()
        for f in self.co["folds"]:
            fit = set(f["fit"])
            val = set(f["validation"])
            self.assertTrue(all(self.rows[j]["label_available_at"] < f["start"] for j in fit))
            self.assertTrue(
                all(
                    self.rows[j]["forecast_origin"]
                    < f["start"]
                    <= self.rows[j]["label_available_at"]
                    for j in f["purged"]
                )
            )
            self.assertFalse(seen & val)
            seen.update(val)
            self.assertFalse(
                set(self.rows[j]["forecast_origin"] for j in fit)
                & set(self.rows[j]["forecast_origin"] for j in val)
            )
        self.assertEqual(len(seen), 385)

    def test_calendar_uses_correct_month(self):
        r = dict(
            frequency="monthly",
            horizon=3,
            forecast_origin="2020-02-01",
            history_end="2019-11-30",
            history_start="2019-04-01",
        )
        v, s, y = signals(r, [30, 31, 30, 31, 31, 30, 31, 30])
        self.assertEqual(v[4], 2)
        self.assertEqual(y[-1], [29.0, 31.0, 30.0])

    def test_weekday_alignment(self):
        r = dict(
            frequency="daily", horizon=9, forecast_origin="2010-05-01", history_end="2010-04-30"
        )
        x, s, y = signals(r, [i % 7 + 1 for i in range(96)])
        self.assertEqual(y[-1], [(96 + i) % 7 + 1 for i in range(9)])

    def test_strict_availability_not_same_day(self):
        r = dict(
            entity="A",
            dataset="x",
            forecast_origin="2000-01-01",
            target_end="2000-01-20",
            point="1",
            label_available_at="2000-02-01",
        )
        rows = [
            r,
            dict(r, point="2", label_available_at="2000-02-02"),
            dict(r, point="3", forecast_origin="2000-02-02"),
        ]
        self.assertEqual(banks(rows, [0, 1, 2], 2), [0])

    def test_no_domain_or_horizon_ban(self):
        r = dict(
            entity="A",
            dataset="x",
            forecast_origin="2000-01-01",
            target_end="2000-01-20",
            point="1",
            label_available_at="2000-02-01",
            horizon=2,
        )
        rows = [
            r,
            dict(r, dataset="y", point="2", horizon=19),
            dict(r, point="3", forecast_origin="2000-02-02"),
        ]
        s = np.array([[1, 0, 0.35], [0, 1, 0.8], [0.35, 0.8, 1]])
        prev, top, margin, count = choose_sources(rows, [0, 1], 2, s)
        self.assertEqual((prev, top, count), ([0], [1], 2))
        self.assertAlmostEqual(margin, 0.45)

    def test_train_only_scale(self):
        x = self.x.copy()
        z = standardize(x, 300)
        x[300:] *= 1000
        np.testing.assert_array_equal(z[:300], standardize(x, 300)[:300])

    def test_no_label_to_self_or_future(self):
        f = self.fold
        sim = np.eye(len(self.rows))
        g = graph_for_fold(self.co, f, self.x, sim)
        n = g["nfit"]
        y = np.zeros((n, len(POLICIES)))
        base = blocks(g, self.x[g["ids"]], y)
        y[-1, :] = 500
        altered = blocks(g, self.x[g["ids"]], y)
        # Last fit node is never a source for any training row.
        for a, b in zip(base, altered):
            np.testing.assert_array_equal(a[:n], b[:n])
        self.assertLess(max(g["edge_index"][0]), n)

    def test_both_graph_layers_are_trainable(self):
        f = self.fold
        g = graph_for_fold(self.co, f, self.x, np.eye(len(self.rows)))
        n = g["nfit"]
        y = np.random.default_rng(3).normal(size=(n, len(POLICIES)))
        parts = blocks(g, self.x[g["ids"]], y)
        for mode in ("local", "both"):
            batch = matrix(mode, parts, g, g)
            old = CONFIG["epochs"]
            try:
                CONFIG["epochs"] = 1
                pred, trace, _ = run_seed(batch, n, y, SEEDS[0])
            finally:
                CONFIG["epochs"] = old
            self.assertEqual(pred.shape, (len(f["validation"]), len(POLICIES)))
            self.assertEqual(
                bool(np.all(np.array(trace["initial_neighbor_gradient"]) > 0)), mode == "both"
            )
            self.assertEqual(batch[0].shape[1], 80)


if __name__ == "__main__":
    unittest.main()
