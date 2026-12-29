"""Synthetic #803 tests. No pilot artifacts or market observations required."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_pool_metrics as m


class PoolMetrics(unittest.TestCase):
    def setUp(self):
        self.y = np.ones((5, 4))
        self.d = [np.ones((n, 4)) for n in (64, 64, 64, 64, 512)]
        self.pool = [a.copy() for a in self.d]
        for i in (2, 3):
            self.d[i][:, 2] = 1.25

    def report(self):
        result = m.compare(self.y, self.d, self.pool)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        return result

    def test_registered_order_and_stock_gain(self):
        plan = json.loads(m.REG.read_text(encoding="utf8"))
        report = self.report()
        self.assertEqual(report["dates"], plan["dates"])
        self.assertEqual(report["fields"], ["spot", "output", "stock", "basis"])
        self.assertEqual(list(report["months"]), plan["dates"])
        self.assertEqual([s["n"] for s in report["months"].values()], [64, 64, 64, 64, 512])
        self.assertEqual(report["summary"]["d"]["mae"], [0., 0., .1, 0.])
        self.assertEqual(report["summary"]["d"]["direction"], [5]*4)
        self.assertEqual(report["summary"]["d"]["joint_close"], 3)
        self.assertEqual(report["summary"]["pool"]["joint_close"], 5)
        self.assertEqual(report["change"]["energy"], -.1)
        self.assertEqual(len(report["gates"]), 9)
        self.assertTrue(all(report["gates"].values()))

    def test_march_spread_and_equal_dates(self):
        # Two distinct atoms with equal mass. Half the expected distance is 1.
        self.pool[4][:256, 1] = -1.
        self.pool[4][256:, 1] = 3.
        report = self.report()
        point = report["months"]["2026-03"]["pool"]
        self.assertEqual(point["distance"], 2.)
        self.assertEqual(point["half_spread"], 1.)
        self.assertEqual(point["energy"], 1.)
        self.assertEqual(point["branch_joint_close"], 0.)
        self.assertTrue(point["joint_close"])
        self.assertEqual(report["summary"]["pool"]["mae"], [0.]*4)
        self.assertEqual(report["summary"]["pool"]["energy"], .2)
        self.assertFalse(report["gates"]["no_energy_deterioration"])
        self.assertFalse(report["gates"]["score_go_forward"])

    def test_no_offset_of_december_january_or_may(self):
        for idx, key in ((2, "dec_stock_improved"), (3, "jan_stock_improved"), (0, "may_stock_no_worse")):
            with self.subTest(idx=idx):
                self.pool[idx][:, 2] = 1.25 if idx else 1.001
                gates = self.report()["gates"]
                self.assertFalse(gates[key])
                self.assertFalse(gates["score_go_forward"])
                self.pool[idx][:, 2] = 1.

    def test_august_loss_not_replaced_by_new_month(self):
        self.pool[1][:, 1] = 1.015625
        report = self.report()
        self.assertGreater(report["summary"]["pool"]["joint_close"], report["summary"]["d"]["joint_close"])
        self.assertTrue(report["gates"]["no_joint_direction_lost"])
        self.assertFalse(report["gates"]["no_joint_close_lost"])
        self.assertFalse(report["gates"]["score_go_forward"])

        self.d[1][:, 1] = 1.5
        self.d[2][:, 1] = -1.
        self.pool[1][:, 1] = -1.
        report = self.report()
        self.assertEqual(report["summary"]["pool"]["joint_sign"], report["summary"]["d"]["joint_sign"])
        self.assertFalse(report["gates"]["no_joint_direction_lost"])
        self.assertTrue(report["gates"]["no_joint_close_lost"])
        self.assertFalse(report["gates"]["score_go_forward"])

    def test_separate_price_and_basis_mean_absolute_errors(self):
        for col, key in ((0, "no_price_deterioration"), (3, "no_basis_deterioration")):
            with self.subTest(col=col):
                # Opposite signed errors cancel in the mean, but not the mean absolute error.
                self.pool[1][:, col] += .003
                self.pool[4][:, col] -= .003
                report = self.report()
                self.assertAlmostEqual(report["change"]["mae"][col], .006/5)
                self.assertEqual([k for k, val in report["gates"].items() if not val], [key, "score_go_forward"])
                self.pool[1][:, col] = self.pool[4][:, col] = 1.

    def test_tie_strictly_inside_threshold(self):
        report = self.report()
        rows, delta = report["months"], report["change"]
        h = np.nextafter(m.TOL, 0.).item()
        for day in ("2025-12", "2026-01"):
            rows[day]["change"]["absolute_error"][2] = -m.TOL
        rows["2025-05"]["change"]["absolute_error"][2] = h
        delta["energy"] = delta["mae"][0] = delta["mae"][3] = h
        self.assertTrue(m._gates(rows, delta)["score_go_forward"])
        rows["2025-12"]["change"]["absolute_error"][2] = -h
        rows["2025-05"]["change"]["absolute_error"][2] = m.TOL
        delta["energy"] = delta["mae"][0] = delta["mae"][3] = m.TOL
        gates = m._gates(rows, delta)
        self.assertEqual({k for k, v in gates.items() if v},
                         {"jan_stock_improved", "no_joint_direction_lost", "no_joint_close_lost"})

    def test_zero_and_exact_band(self):
        self.y[0, 0] = .01
        self.pool[0][:, 0] = 2.**-64
        point = self.report()["months"]["2025-05"]["pool"]
        self.assertEqual(point["absolute_error"][0], .01)
        self.assertTrue(point["joint_close"])
        self.y[0, 0] = np.nextafter(.01, 1.)
        self.assertFalse(self.report()["months"]["2025-05"]["pool"]["joint_close"])
        self.y[0, 0] = 0.
        self.assertFalse(self.report()["months"]["2025-05"]["pool"]["joint_sign"])
        self.pool[0][:, 0] = 0.
        self.assertTrue(self.report()["months"]["2025-05"]["pool"]["joint_sign"])

    def test_reject_bad_inputs_before_any_score(self):
        bad = self.pool[-1].copy()
        bad[-1, -1] = np.nan
        with patch.object(m.score, "metrics") as metrics:
            for y, d, p in ((self.y[:4], self.d, self.pool), (self.y, self.d[:-1], self.pool),
                            (self.y, self.d, self.pool + self.pool[:1]), (self.y, self.d, self.pool[::-1]),
                            (self.y, self.d, self.pool[:4]+[bad]),
                            (self.y, self.d, self.pool[:4]+[np.ones((511, 4))]),
                            (np.ma.masked_all((5, 4)), self.d, self.pool),
                            (self.y, self.d, self.pool[:4]+[np.ones((512, 4), complex)])):
                with self.assertRaises(ValueError):
                    m.compare(y, d, p)
            metrics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
