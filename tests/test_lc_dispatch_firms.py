"""Portable geometry tests and a separate optional private linear-program cross-check."""
import unittest

from scripts.lc_evidence import dispatch_firms as f


class FirmTests(unittest.TestCase):
    def test_capped_extremes(self):
        self.assertEqual(f.span([5, 9, 1], .5), (3., 7.))
        self.assertEqual(f.span([9, 1, 5]), (1., 9.))
        for y in f.span([1., 5., 9.], 1/3):
            self.assertAlmostEqual(y, 5.)
        for x, cap in (([], 1), ([1., 1.], .49), ([0., 1.], 1), ([float("inf")], 1)):
            with self.assertRaises(ValueError):
                f.span(x, cap)

    def test_shared_scale_and_closed_rounding(self):
        seq = [(1., 1.), (1., 1.)]
        self.assertEqual(f.scales([7., 8.], seq)[1:], (7.5, 7.5))
        self.assertFalse(f.fits(*f.scales([7., 8.], seq, half=0)[1:]))
        self.assertTrue(f.fits(*f.scales([7., 14.], [(1., 1.), (2., 2.)], half=0)[1:]))
        with self.assertRaises(ValueError):
            f.scales([7., 8.], seq[:1])

    def test_disjoint_mixed_support(self):
        # The first quarter pins scale to 1. The two candidate prices in the second
        # quarter intersect at 2, so a target 1.5 excludes the interior of [0,1].
        pairs = [[(1., 1.)]*2, [(1., 3.), (3., 1.)]]
        self.assertEqual(f.mixed([1., 1.5], pairs, half=0), [[0., .25], [.75, 1.]])
        self.assertEqual(f.mixed([1., 1.5], pairs, .5, half=0), [])
        bound = f.threshold(lambda cap: bool(f.mixed([1., 1.5], pairs, cap, half=0)), .5)
        self.assertAlmostEqual(bound, .75)

    def test_mixed_corners_and_interior_point(self):
        pairs = [[(1., 1.)], [(1., 3.)]]
        for x in (0., .5, 1.):
            self.assertEqual(f.mixed([1., 1.+2*x], pairs, half=0), [[x, x]])
        self.assertIsNone(f.threshold(lambda cap: False, 1/3))

    def test_nonuniform_support(self):
        # Equal weights fail while arbitrarily timed purchases can match.
        synthetic = [1., 3.]
        g = [[1., 1.], [2., 5., 5.]]
        self.assertTrue(f.fits(*f.scales(synthetic, [f.span(x) for x in g], 0)[1:]))
        self.assertFalse(f.fits(*f.scales(synthetic, [f.span(x, 1/len(x)) for x in g], 0)[1:]))


def verify_private(home):
    """Optional offline check. Solve directly for all weights and the reciprocal scale."""
    import numpy as np
    from scipy.optimize import linprog, minimize_scalar

    report, tables = f.build(home)
    info = report["procurement"]
    prices = [r["ore_purchase_cny_t"] for r in tables["永杉采购与销售成本.csv"]]
    dates = f.measurement(home, "daily_local.csv", "计算结果")
    groups = [[float(r["sc6_cny"]) for r in dates if r["month"] == t and r["sc6_cny"]] for t in f.PERIOD]
    monthly = np.array(list(map(np.mean, groups)))

    def peak(windows):
        n = sum(map(len, windows))
        eq = np.zeros((3, n+2))
        ub = np.zeros((6+n, n+2))
        k = 0
        for i, w in enumerate(windows):
            eq[i, k:k+len(w)] = 1
            ub[2*i, k:k+len(w)] = w
            ub[2*i, -2] = -prices[i]-.5
            ub[2*i+1, k:k+len(w)] = -np.array(w)
            ub[2*i+1, -2] = prices[i]-.5
            for j in range(k, k+len(w)):
                ub[6+j, j] = 1
                ub[6+j, -1] = -1/len(w)
            k += len(w)
        target = np.zeros(n+2)
        target[-1] = 1
        lp = linprog(target, A_ub=ub, b_ub=np.zeros(6+n), A_eq=eq, b_eq=np.ones(3))
        f.require(lp.status in (0, 2), "LP failed")
        return lp.fun if lp.success else None

    for row in info["separate_fixed_windows"]:
        lag = row["lag"]
        blocks = [groups[i-lag:i-lag+3] for i in (3, 6, 9)]
        grids = [[np.mean(x) for x in b] if row["frequency"] == "month_mean" else sum(b, []) for b in blocks]
        value = peak(grids)
        f.require((value is not None) == row["fits"], "Direct feasibility")
        if value is not None:
            f.close(value, row["min_peak_over_uniform"], 1e-6)

    def joint(x):
        return peak((monthly[2:-1]*(1-x) + monthly[3:]*x).reshape(3, 3))

    intervals = info["mixed_current_share"]
    for x in np.linspace(0., 1., 251):
        f.require((joint(x) is not None) == any(lo <= x <= hi for lo, hi in intervals), "LP comparison")
    f.require(len(intervals) == 1, "Expected one connected candidate interval in this snapshot")
    lo, hi = intervals[0]
    res = minimize_scalar(lambda x: joint(x)/3, method="bounded", bounds=(lo, hi), options={"xatol": 1e-12})
    f.require(res.success, "LP peak check")
    f.close(res.fun, info["mixed_min_peak_month_weight"], 1e-7)
    print("Verified 8 native windows, 251 fixed mixes and the mixed concentration threshold.")
