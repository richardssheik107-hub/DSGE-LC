"""#397. Portable inventory checks with synthetic states, no survey access."""
from types import SimpleNamespace as Bag
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import live_opening_verify as check


class OpeningChecks(unittest.TestCase):
    def test_paths_follow_sorted_waypoints_including_retries(self):
        pre = check.src.empirical.PRE
        self.assertEqual(len(pre), 11)
        levels = [dict(stage="pre", month=month, label=month+"-25", primary_t=8.,
                       total_t=10., smelter_t=5. if month == pre[-1] else 9.) for month in pre]
        with patch.object(check.src.empirical, "monthly", return_value=(levels, None)):
            marks = check.src.covers(None)
        self.assertEqual(list(marks), ["april_total", "april_primary", "median_total", "median_primary"])
        self.assertEqual(list(marks.values()), [.5, .625, .9, 1.125])

        def row(value, tag, passed=True):
            return dict(reference=.2, opening=value, tag=tag, passed=passed)
        first = [row(.4, "intermediate"), row(.5, "april_total")]
        second = [row(.625, "april_primary", False), row(.58, "intermediate"),
                  row(.625, "april_primary")]
        self.assertEqual(check.check_order(first+second, marks), 2)
        with self.assertRaises(ValueError):
            check.check_order(first+[row(.9, "median_total", False)], marks)
        with self.assertRaises(ValueError):
            check.check_order(first+second[:-1]+[row(.625, "intermediate")], marks)
        with self.assertRaises(ValueError):
            check.check_order(first, dict(reversed(list(marks.items()))))

    def test_initial_change_only_free_inventory(self):
        m = Bag(center=np.arange(27, dtype=float)*.01, c0=Bag(q=2.),
                e=.4, p=Bag(inventory_survival=.95))
        center = m.center.copy()
        center[14:16] = [.1, -.3]
        t = Bag(m=m, h=np.array([.1, -.3, .2]), center=center.copy(), protected=.08,
                anchor=.13, opening=.7)
        root = check.opening(t)
        self.assertAlmostEqual(float(root[18]), 1.32)
        np.testing.assert_array_equal(np.flatnonzero(root != center), [18])
        np.testing.assert_array_equal(t.center, center)
        np.testing.assert_allclose(check.src.state(t, [None])[0][0], root)
        t.center = root
        with self.assertRaises(ValueError):
            check.opening(t)
        t.center, t.opening = center, .01
        with self.assertRaises(ValueError):
            check.opening(t)

    def test_zero_rush_and_one_sided_derivative(self):
        g = np.array([[-.13, 0., 1.e-13, .24], [-1., -1.e-8, 1.e-6, 2.]])
        for rate in [.3, .94]:
            actual = check.rush_right(g, rate, 1.e-4)
            np.testing.assert_allclose(actual, -rate*np.maximum(g, 0.), atol=0., rtol=1.e-13)
            np.testing.assert_array_equal(actual[g <= 0.], 0.)
        with self.assertRaises(ValueError):
            check.rush_right(g, 0., 1.e-4)

    def test_mixed_rush_and_nonzero_wedge(self):
        p = Bag(inventory_survival=.9, gamma=[2., 2., 2., 2.], beta=.95,
                storage_linear=.02, storage_quadratic=.1)
        m = Bag(p=p, share=.5, late=.25, e=.18, u=3., factor=4., c0=Bag(spot=1., q=2.), qref=2.)
        x, y = np.zeros((1, 27)), np.zeros((16, 27))
        x[:, 18], y[:, 18] = 1., .2
        x[:, 5], y[:, 5] = 1., 1.
        z = dict(q=np.array([1.]), c=np.ones(1), inv=np.array([.2]), spot=np.ones(1),
                 forward=np.array([.95]), bond_price=np.array([.95]), consumption=np.ones((1, 4)),
                 U=np.zeros(1))
        f = dict(q=np.repeat([.4, .8], 8), c=np.ones(16), inv=np.full(16, .2),
                 spot=np.repeat([.8, 1.4], 8), consumption=np.ones((16, 4)),
                 U=3.*np.repeat([0., .11], 8))
        values, wedge, sdf = check.risk.pricing(p, z, f)
        self.assertAlmostEqual(float(values[0, 0]), 1.1)
        delta, errors = check.carry(Bag(m=m), x, z, y, f, wedge, sdf)
        expected = 1.+.02+.02-1.6-.9*.95*(1.1+.5*.33*.5)
        self.assertAlmostEqual(float(delta[0]), expected)
        self.assertLess(max(errors["e24_wedge"], errors["right_derivative"]), 1.e-13)
        self.assertGreater(errors["stock"], 0.)
        _, wrong = check.carry(Bag(m=m), x, z, y, f, np.zeros_like(wedge), sdf)
        self.assertAlmostEqual(wrong["e24_wedge"], .9*.95*.15)

    def test_old_settlement_new_collateral(self):
        p = Bag(al=1., a0=1., inventory_survival=.95, storage_linear=.01, collateral_bar=.1)
        t = Bag(m=Bag(p=p, late=.5, e=.1), extra=False, volume=np.inf)
        x = np.zeros((1, 27))
        x[:, 14:17] = [.4, -.6, 1.5]
        z = {k: np.ones(1) for k in ("spot", "ds", "point_price", "advance_price", "cq",
                                      "cj", "extra", "adjustment", "storage", "q", "c", "w",
                                      "nd", "y0", "pb", "yb", "ac", "bond_price", "output")}
        z.update(next_bonds=np.array([[0., -.2, 0., .2]]), consumption=np.ones((1, 4)),
                 collateral=np.array([.1]), h=np.array([[.3, .4, -.7]]))
        _, room, _, paid = check.risk.cash(t, x, z)
        np.testing.assert_allclose(paid, [[-.2, .3, -.1]])
        self.assertAlmostEqual(float(room[0]), .13)
        z["h"] = np.array([[-.2, .2, 0.]])
        _, room, _, second = check.risk.cash(t, x, z)
        np.testing.assert_array_equal(second, paid)
        self.assertAlmostEqual(float(room[0]), .2)

    def test_accounting_error_thresholds(self):
        self.assertEqual(check.threshold("transfer"), 1.e-12)
        self.assertEqual(check.threshold("transition"), 1.e-11)
        self.assertEqual(check.threshold("rush"), 1.e-8)
        with self.assertRaises(ValueError):
            check.combine({}, dict(stock=np.nan))


if __name__ == "__main__":
    unittest.main()
