"""Receipt flows, cancellation exposure, signed contributions and independent optional raw replay."""
from copy import deepcopy
import statistics as st
import unittest

import numpy as np

from scripts.lc_evidence import warrant_clock as w
from scripts.lc_evidence.record import read

m, wi, term = w.m, w.wi, w.term


class CalendarTests(unittest.TestCase):
    def test_quarter_turn(self):
        # The cut occurs at the end of March, July or November, after same-month delivery.
        for j in range(1, 13):
            first = f"2024-{j:02d}-01"
            dates = wi.months("2024-01", "2025-03")
            e1, e2 = dates[j]+"-12", dates[j+1]+"-12"
            a, b, n = wi.pair_dates(first, e1, e2)
            self.assertEqual((a, b), [(0, 0), (0, 1), (1, 1), (0, 0)][(j-1) % 4])
            self.assertTrue(28 <= n <= 31)
        with self.assertRaises(ValueError):
            wi.pair_dates("2024-12-13", "2025-02-14", "2025-03-12")

    def test_unseen_moves_conditional_on_clearing(self):
        previous = dict(total=25)
        record = dict(total=18, registrations=4, cancellations=11)
        panel = {"preceding": previous, "period": record}
        self.assertIsNone(wi.deadline("period", "preceding", panel, {})["minimum_unseen"])
        rows = {"period": {"site": dict(last=24, logout=9), "other": dict(last=1, logout=2)}}
        report = wi.deadline("period", "preceding", panel, rows)
        self.assertEqual(report["minimum_unseen"], 14)
        self.assertEqual(report["minimum_if_sites_fixed"], 15)
        record["registrations"] = 5
        with self.assertRaises(ValueError):
            wi.deadline("period", "preceding", panel, rows)

    def test_first_difference_endpoints(self):
        for n in [12, 20]:
            for lag in [0, 1, 4]:
                for w0 in [1, 3]:
                    masks = term.indices(n, lag, w0)
                    self.assertEqual(len(masks), n-w0+1)
                    for a, mask in enumerate(masks):
                        blocked = set(range(a, a+w0))
                        want = [not blocked.intersection({i, i-lag}) for i in range(lag, n)]
                        np.testing.assert_array_equal(want, mask)

    def test_strict_interior_only(self):
        rng = np.random.default_rng(4720)
        p, f1, f2, g = rng.normal(size=(4, 20, 10))
        # Flat controls are not needed for the dated movement and cannot enter stock changes.
        z = dict(p=p, f1=f1, f2=f2, am=f1, g=g, gap=np.full_like(p, 30.))
        added = rng.integers(10, 20, (20, 10))
        erased = rng.integers(0, 10, (20, 10))
        z.update(w_reg=added, w_logout=erased)
        sem = np.cumsum(added-erased, axis=1)
        z["w1"] = np.roll(sem, 1, axis=1)+np.arange(20)[:, None]
        z["w2"] = np.roll(sem, 2, axis=1)+np.arange(20)[:, None]
        ix = np.arange(8, 20)
        for lag in (1, 2):
            result = m.panel(z, ix, [2], [(2, 5)], lag=lag)
            got = result["movements"]["3-6"]["following"]["basis"]
            target = (added-erased)[ix, 3:6-lag].sum(1).astype(float)
            expected = st.correlation((f1-p)[ix, 2], target)
            self.assertAlmostEqual(expected, got["net"])
            self.assertAlmostEqual(expected, got["reg"]+got["minus_cancel"])


class Arithmetic(unittest.TestCase):
    def test_exact_decomposition(self):
        rng = np.random.default_rng(6281)
        g, x, p, f1, f2, end = rng.normal(size=(6, 20))
        r = m.projection(g, x, f1-p, f1-f2, 19*st.stdev(g)*st.stdev(end))
        for name, y in [("basis", f1-p), ("curve", f1-f2), ("far", f2-p)]:
            scale = st.stdev(g)*st.stdev(end)
            total = st.covariance(g, y)/scale
            explain = st.covariance(g, x)*st.covariance(x, y)/st.variance(x)/scale
            np.testing.assert_allclose(r[name], [total, explain, total-explain], atol=1.e-13)
        x[0] = 0.
        self.assertIsNotNone(m.corr(g, x))
        self.assertIsNone(m.corr(g, np.zeros(20)))

    def test_repeated_rank_and_groups(self):
        np.testing.assert_array_equal(m.tied(np.array([7., 9., 1., 1., 7.])), [2.5, 4., .5, .5, 2.5])
        k = np.arange(20)
        x = (k % 4)*30. + k//4
        y = (k % 4)*30. - k//4
        a = m.stats(x, y, k)
        self.assertGreater(a["raw"], .9)
        self.assertAlmostEqual(a["by_cycle"], -1.)
        self.assertAlmostEqual(a["between"]+a["within"], st.correlation(x, y))
        with self.assertRaises(ValueError):
            m.deletions(np.array([0, 1, 4, 5, 6]), 1)

    def test_missing_flow_and_inconsistent_totals(self):
        a = np.array([3., 7., 11., 13.])
        b = np.array([4., 0., 1., -1.])
        self.assertNotIn("reg", m.flow(a, b, None, None, np.arange(4), False))
        with self.assertRaises(ValueError):
            m.flow(a, b, b, np.ones_like(b), np.arange(4), False)

    def test_maturity_and_warehouse_splits(self):
        a = np.array([2., 4., 8., -1.])
        c = np.array([.5, .4, .6, .7])
        b = np.array([3., 4., 6., 8.])
        _, term2, term3 = term.term(a, b, c)
        _, site, rest = term.warehouse(a, c, b)
        self.assertAlmostEqual(term2+term3, st.correlation(a, b))
        self.assertAlmostEqual(site+rest, st.correlation(a, b))
        r = st.correlation(a, c)
        s = st.correlation(b, c)
        self.assertAlmostEqual(m.partial(a, b, c), (st.correlation(a, b)-r*s)/np.sqrt((1-r*r)*(1-s*s)))

    def test_portable(self):
        book = w.validate(read(w.OUT))
        self.assertEqual(book["audit"]["days"], 443)
        self.assertEqual(book["groups"]["fixed"]["primary"]["n"], 12)
        self.assertEqual(book["audit"]["third_after_tape"], 2)
        bad = deepcopy(book)
        bad["groups"]["all"]["primary"]["movements"]["3-6"]["projected"]["basis"][1] += .01
        with self.assertRaises(ValueError):
            w.validate(bad)
        book["audit"]["deadlines"][3]["minimum_unseen"] = 0
        with self.assertRaises(ValueError):
            w.validate(book)


if __name__ == "__main__":
    unittest.main()
