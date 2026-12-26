"""Only synthetic examples; the China-side monthly records stay local."""
from random import Random
from unittest import TestCase
from tests.lc_live_highs import setUpModule  # Release the default LP pool at module boundaries.

from scripts.lc_evidence.buildout_market import LAGS, _cumulative, _floor, _flows


class TimingTests(TestCase):
    def test_opening_and_terminal_are_not_domestic_disappearance(self):
        a, d = [3, 6, 2, 9], [6, 2, 9, 4]
        self.assertTrue(_cumulative(a, d, 1, 1))
        self.assertFalse(_cumulative(a, d, 0, 0))
        self.assertTrue(_flows(a, d, 1, 1))

    def test_unknown_does_not_cancel_earlier_mismatches(self):
        self.assertTrue(_cumulative([2, 5, 1], [2, None, 1], 0, 0))
        self.assertFalse(_cumulative([2, 5, 1], [2, 0, 1], 0, 0))
        self.assertFalse(_cumulative([2, 5, 1], [3, None, 1], 0, 0))
        with self.assertRaises(ValueError):
            _cumulative([2, 5, 1], [None, None, 1], 0, 0)

    def test_rounding_bands_only_on_arrivals(self):
        self.assertFalse(_flows([5, 9], [5.4, 9.5], 0, 0))
        self.assertTrue(_flows([5, 9], [5.4, 9.5], 0, 0, .5))
        self.assertFalse(_flows([5, 9], [5.4, 9.6], 0, 0, .5))

    def test_independent_methods_with_and_without_missing_month(self):
        rng = Random(1217)
        for trial in range(8):
            a = [rng.randint(2, 8) for _ in range(6)]
            d = [rng.randint(2, 8) for _ in a]
            if trial < len(d):
                d[trial] = None
            for low, high in LAGS:
                self.assertEqual(_cumulative(a, d, low, high), _flows(a, d, low, high))


class OriginTests(TestCase):
    def test_reallocate_exports_and_recompute_the_denominator(self):
        flows = [(14, 2, 31, 7), (14, 2, 32, 8)]
        base, doubled = (_floor(10, flows, k) for k in (1., 2.))
        self.assertEqual(base["floor_t"], 16)
        self.assertEqual(base["zero_cap"], 3)
        self.assertAlmostEqual(base["min_share"], 16/65)
        self.assertAlmostEqual(doubled["min_share"], 8/67)
        self.assertEqual(_floor(10, flows, 3)["floor_t"], 0)

    def test_country_minima_cannot_share_the_same_inventory(self):
        individual = _floor(6, [(7, 1, 20, 6)], 1.)
        pooled = _floor(6, [(14, 1, 20, 6)], 1.)
        self.assertEqual(individual["min_share"], 0.)
        self.assertGreater(pooled["min_share"], 0.)

    def test_binding_interior_date_blocks_terminal_shortcut(self):
        with self.assertRaises(ValueError):
            _floor(5, [(12, 1, 20, 6), (2, 1, 20, 18)], 1.)
        with self.assertRaises(ValueError):
            _floor(5, [(2, 3, 20, 6)], 1.)


def verify_private(home):
    """Recheck every published origin bound with a free monthly stock/export LP.

    Private inputs required. No output files, no calibration. Uses the validated
    data ledger, but builds the constraints without the constructive allocation.
    """
    import numpy as np
    from scipy.optimize import linprog
    from scripts.lc_evidence import buildout_market as b
    from scripts.lc_evidence.record import months, require

    summary, tables = b.build(home)
    ledger, _ = b._inputs(home)
    records = tables["两国货源表观去向.csv"]
    counts = dict(tonnes=0, share=0, threshold=0)
    gap = 0.
    for row in records:
        start, end = b.WINDOWS[row["window"]]
        dates = months(start, end)
        n = len(dates)
        series = [ledger[m] for m in dates]
        opening = "2023-06" if start == "2023-07" else "2024-12"
        surveys = [ledger[m][row["stock"]] for m in [opening, *dates]]
        tol = np.asarray([.5 if row["precision"] == "adverse" and m >= "2025-01" else 0. for m in dates])
        method = row["measure"] if row["measure"] != "CN" else "netWgt"
        target = np.asarray([
            r[method+"_chile"] + r[method+"_argentina"] if row["origin"] == "both"
            else r[method+"_"+row["origin"]] for r in series
        ]) - tol * (2 if row["origin"] == "both" else 1)
        exports = [r["X"]+eps*(r["month"] == "2025-09") for eps, r in zip(tol, series)]
        # In the adverse September case both total imports and exports rise together.
        net = np.asarray([r[row["output"]]+r["M"]-r["X"] for r in series])
        # T = all stock, Z = target stock, E = target re-exports.
        mat = np.identity(3*n+2)
        T, Z, E = mat[:n+1], mat[n+1:2*n+2], mat[2*n+2:]
        F = Z[:-1] - Z[1:] - E
        A = T[:-1] - T[1:]
        lhs = np.vstack([Z-T, -F, F-A])
        rhs = np.r_[np.zeros(n+1), target, net-target]
        tests = [("tonnes", row["cap"], 0., row["floor_t"]),
                 ("share", row["cap"], row["min_share"], 0.)]
        if row["cap"] == 1.:
            tests.append(("threshold", row["zero_cap"], 0., 0.))
        for name, cap, share, expected in tests:
            bounds = [(v, v*cap) for v in surveys]+[(0, None)]*(n+1)+[(0, x) for x in exports]
            # At an attained minimum share r, min(sum(f)-r*sum(a)) is zero.
            require(net.sum()+surveys[0]-cap*surveys[-1] > 0, "Nonpositive denominator possible")
            sol = linprog((F-share*A).sum(axis=0), A_ub=lhs, b_ub=rhs, bounds=bounds, method="highs")
            require(sol.success, "Stock LP failed")
            value = sol.fun+target.sum()-share*net.sum()
            gap = max(gap, abs(value-expected))
            require(abs(value-expected) < 1e-6, "Inventory optimum differs")
            counts[name] += 1
    require(counts["tonnes"] == counts["share"] == summary["scenarios"], "Incomplete recheck")
    return dict(checks=sum(counts.values()), by_test=counts, max_abs_gap_t=gap)
