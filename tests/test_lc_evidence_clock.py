import unittest
from math import log, sqrt

import numpy as np

from scripts.lc_evidence import clock as c


class Calendar(unittest.TestCase):
    def test_day_month(self):
        self.assertEqual(c.ending("2024-02"), "2024-02-29")
        self.assertEqual(c.ending("2025-02"), "2025-02-28")
        self.assertEqual(c.when("2022-11-30"), 0)
        self.assertEqual(c.when("2025-10-11"), 35)
        self.assertEqual(c.when(""), c.DISABLED)
        self.assertEqual(c.cap(14, "cutoff"), 34)
        self.assertEqual(c.cap(14, 3), 17)

    def test_reports_vs_levels(self):
        tab = [{j: c.ending(m) for j in ("P", "B", "M", "Q", "Q_strict", "Q_levels")} for m in c.REFERENCE]
        tab[23]["Q_strict"] = tab[23]["Q_levels"] = ""
        a = c.design(tab, "dated_postclose")[c.fs.SLICES["Q"]]
        b = c.design(tab, "dated_levels")[c.fs.SLICES["Q"]]
        self.assertEqual(a[22], c.DISABLED)
        self.assertEqual(a[23], 24)
        self.assertEqual(b[23], c.DISABLED)
        np.testing.assert_array_equal(c.design(tab, "index")[c.fs.SLICES["Q"]], np.arange(1, 35))
        tab[23]["Q"] = "2025-05-03"
        self.assertEqual(c.design(tab, "dated_growth")[c.fs.SLICES["Q"]][22], 30)

    def test_intervals(self):
        self.assertEqual(c.gap(100, 101, 0.5, 0.5), 0.0)
        self.assertAlmostEqual(c.gap(10, 20), log(2))
        self.assertAlmostEqual(c.gap(10, 20, 1, 2), log(18 / 11))
        self.assertAlmostEqual(c.gap(20, 10, 2, 1), log(18 / 11))
        with self.assertRaises(ValueError):
            c.gap(1, 3, 1, 0.5)
        z = c.floor([0.0, 0.0, 1.0])
        self.assertAlmostEqual(z["min_pooled_rms_log"], 0.5 / sqrt(3))
        self.assertEqual(z["min_shared_uniform_log"], 0.5)
        self.assertEqual(z["best_omission_rms_log"], 0.0)

    def test_audit(self):
        a = c.verify()
        self.assertFalse(a["actual_forecast"])
        self.assertFalse(a["complete_real_time_archive"])
        self.assertEqual(len(a["primary"]), 40)
        self.assertEqual(len(a["versions"]), 7)
        self.assertFalse(a["uncertainty_fitted"])
