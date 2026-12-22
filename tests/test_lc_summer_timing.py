"""Clock integrity, no forward use and independent centered-sum identities for §141."""
import copy
import unittest
from statistics import variance

import numpy as np

from scripts.lc_evidence import summer_timing as st
from scripts.lc_evidence import summer_timing_sources as src


class SummerTiming(unittest.TestCase):
    def test_chronology(self):
        days = ["2025-08-01", "2025-08-04", "2025-08-08", "2025-08-11", "2025-08-12"]
        for stamp, answer in [("2025-08-01 09:09", "2025-08-04"),
                              ("2025-08-08 08:59", "2025-08-08"),
                              ("2025-08-08 09:00", "2025-08-11"),
                              ("2025-08-08", "2025-08-11"),
                              ("2025-08-09 08:30", "2025-08-11"),
                              ("2025-08-11 08:42", "2025-08-11"),
                              ("2025-10-14", None)]:
            self.assertEqual(src.first_session(stamp, days), answer)

    def test_sequential(self):
        x = np.random.default_rng(1873).normal(size=15)
        actual = st.sequential(x)
        expected = [((n-1)*variance(x[:n])-(n-2)*variance(x[:n-1]))/(14*variance(x))
                    for n in range(12, 16)]
        np.testing.assert_allclose(actual, expected, atol=1.e-13)
        y = 1.5+x*4.
        np.testing.assert_allclose(st.sequential(y), expected, atol=1.e-13)
        # Replacing the final value cannot change any earlier unscaled update.
        y = x.copy()
        y[-1] += 50
        np.testing.assert_allclose(np.array(st.sequential(y)[:3])*variance(y),
                                   np.array(actual[:3])*variance(x), atol=1.e-12)
        with self.assertRaises(ValueError):
            st.sequential(np.zeros(15))

    def test_price_bound(self):
        x = np.array([1., -2., 3., -4., 5., -6., 7., -8., 9., -10., 11., 0., 0., 2.])
        lo, hi = st.comparison(x, .85)
        for end in [lo, hi]:
            self.assertAlmostEqual((variance(x[:11])/variance([*x, end]))**.5, .85, places=11)
        x[-1] = 100.
        self.assertIsNone(st.comparison(x, .85))

    def test_close_only(self):
        data = {}
        k = ("2025-08-11", "LC2509")
        self.assertIsNone(st.quote(data, *k)["price"])
        data[k] = dict(volume="0", close_price="12")
        self.assertEqual(st.quote(data, *k)["anomaly"], "no_trade")
        data[k].update(volume="3", low_price="12", high_price="12", settlement_flag="outside_range")
        self.assertEqual(st.quote(data, *k)["anomaly"], "one_price+outside_range")
        data[k]["close_price"] = "13"
        with self.assertRaises(ValueError):
            st.quote(data, *k)

    def test_cumulative_and_bound(self):
        self.assertEqual(src.quarter([20, 80, 95]), [60, 15, -45])
        x = src.companies()
        self.assertEqual(x["spurious_extra_decline"], 360)
        self.assertEqual(x["zangge"]["q2_q3_delta_sales"], [2940, 330, -2610])
        panel = {f"2025-0{i}": {"salt_t": t} for i, t in enumerate([8000, 8000, 8000, 7500, 6000, 7100], 4)}
        a = src.physical(panel)
        # Enumerate the extreme firm coverages and rounding combinations separately.
        h = []
        for z in (0., 1.):
            for b in (0., 1.):
                for e in range(8):
                    delta = np.array([1 if (1 << j) & e else -1 for j in range(3)])*50
                    blue = src.quarter(np.array([8500, 20000, 31600])+delta)[2]
                    h.append(3400-30-2154*z+blue*b)
        self.assertEqual(a["q2_q3_floor_with_rounding"], min(h))
        self.assertEqual(a["july_aug_floor_with_rounding"], 1500-10-851)

    def test_discrepancy_kept(self):
        fake = {f"2025-0{i}": dict(sc_t=1000, mica_t=1000, salt_t=1000) for i in range(4, 9)}
        z, rows = src.survey(fake)
        self.assertEqual(len(rows), 12)
        self.assertEqual(z["same_direction"], 0)
        self.assertGreater(len(z["outside"]), 0)

    def test_portable(self):
        result = st.validate(st.read(st.OUT))
        for part in ("release", "price", "spurious", "month"):
            v = copy.deepcopy(result)
            if part == "release":
                v["clocks"]["confirmation"]["first_full"] = "2025-08-08"
            if part == "price":
                v["august"]["ledger"][2] += .01
            if part == "spurious":
                v["companies"]["spurious_extra_decline"] = 180
            if part == "month":
                v["blocks"]["2025-07"]["target"] = "LC2509"
            with self.assertRaises(ValueError):
                st.validate(v)


if __name__ == "__main__":
    unittest.main()
