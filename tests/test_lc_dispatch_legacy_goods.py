"""Independent stock-flow LP and prefix checks for the #742 envelope."""

from warnings import catch_warnings, filterwarnings
import unittest

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from scripts.lc_evidence import dispatch_legacy_goods as goods


SURVIVAL = .99
BAND = .01


def panel(n=1):
    levels = dict(q=1., prev_physical=.5, physical=.5, prev_free=.3, free=.3,
                  picked=.4, flex=.595, batch=.4)
    return {name: np.full((n, 2), value) for name, value in levels.items()}


def printed(s1, s2, width=.0005):
    center = np.array([1., 1., .5, s1, 1., s2])
    return center, center-width, center+width


def solve_lp(x, index, bounds, early, clear, objective=0., fixed=None):
    """Keep actual stocks and shipments as separate variables and equalities."""
    c, u, k, prior, q1, s0, s1, q2, s2, ship1, ship2, inv1, inv2 = np.eye(13)
    p = {name: values[index] for name, values in x.items()}
    initial = prior*p['prev_physical'][0]
    required = p['physical']-p['free']
    a = SURVIVAL
    hold1 = np.zeros(13) if early else u

    equalities = [
        ship1+u-c-prior*p['flex'][0],
        ship2+k-(1. if early else a)*u-prior*p['flex'][1],
        inv1-a*initial-q1+prior*p['picked'][0]+ship1,
        inv2-a*inv1-q2+prior*p['picked'][1]+ship2,
    ]
    limits = [
        c-a*prior*p['prev_free'][0],
        prior*p['batch'][0]-q1, prior*p['batch'][1]-q2,
        prior*required[0]+hold1-inv1, prior*required[1]+k-inv2,
    ]
    if early:
        limits.append(-u-prior*p['flex'][1])
    for measured, realized, output in ((s1-s0, inv1-initial, q1), (s2-s1, inv2-inv1, q2)):
        limits.extend([measured-realized-BAND*output, realized-measured-BAND*output])

    lo, hi = bounds
    decisions = [(0., None), (None, 0.) if early else (0., None), (0., 0. if clear else None)]
    if fixed is not None:
        decisions = [(v, v) for v in fixed]
        if clear and fixed[2] != 0.:
            raise ValueError('Fixed witness exceeds terminal permissions')
    all_bounds = [*decisions, *zip(lo, hi, strict=True), *([(0., None)]*4)]
    with catch_warnings():
        filterwarnings('ignore', 'Unrecognized options detected.*threads.*', OptimizeWarning)
        result = linprog(objective*c, A_ub=limits, b_ub=np.zeros(len(limits)),
                         A_eq=equalities, b_eq=np.zeros(len(equalities)), bounds=all_bounds,
                         method='highs-ds', options=dict(threads=1, primal_feasibility_tolerance=1.e-10,
                                                        dual_feasibility_tolerance=1.e-10))
    if result.status not in (0, 2):
        raise AssertionError(result.message)
    return result


class LegacyGoodsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset = getattr(_Highs, 'resetGlobalScheduler', None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset, True)

    def test_centers_and_joint_precision_match_separate_stock_lp(self):
        x = panel(4)
        x['prev_free'][1] = .04
        x['flex'][2] = [.56, .67]
        x['batch'][3, 1] = 1.001
        samples = (printed(.5, .45), printed(.6, .521), printed(.4, .501),
                   printed(.9, 1.2, width=.001))
        for early in (False, True):
            for clear in (False, True):
                lhs, coef = goods.constraints(x, early, clear)
                for obs in samples:
                    mid, lo, hi = obs
                    center, low_c, high_c = goods.interval(*goods.eliminate(lhs, coef@mid))
                    rounded = goods.rounded(lhs, coef, obs, center)
                    for i, ok in enumerate(center):
                        smallest = solve_lp(x, i, (mid, mid), early, clear, 1.)
                        expected = smallest.status == 0
                        self.assertEqual(ok, expected)
                        if expected:
                            largest = solve_lp(x, i, (mid, mid), early, clear, -1.)
                            self.assertAlmostEqual(low_c[i], smallest.x[0], places=9)
                            self.assertAlmostEqual(high_c[i], largest.x[0], places=9)
                        self.assertEqual(rounded[i], solve_lp(x, i, (lo, hi), early, clear).status == 0)

    def test_joint_precision_keeps_the_same_intermediate_stock(self):
        x = panel()
        x['prev_free'][:] = 0.
        lhs, coef = goods.constraints(x, False, True)
        for data, expect_outer, expect_joint in (
            (printed(.6, .521), True, True),
            (printed(.515, .55, width=np.array([0., 0., 0., .03, 0., 0.])), True, False),
        ):
            mid, lo, hi = data
            center = goods.interval(*goods.eliminate(lhs, coef @ mid))[0]
            outer = goods.interval(*goods.eliminate(lhs, coef @ mid+abs(coef)@(hi-mid)))[0]
            self.assertFalse(center[0])
            self.assertEqual(outer[0], expect_outer)
            self.assertEqual(solve_lp(x, 0, (lo, hi), False, True).status == 0, expect_joint)
            self.assertEqual(goods.rounded(lhs, coef, data, center)[0], expect_joint)

    def test_inherited_lots_loss_and_end_reserve_are_counted_once(self):
        x = panel()
        c = SURVIVAL*.1
        for early, u, k in ((False, .1, .07), (False, .1, 0.), (True, -.09, 0.)):
            f1 = .595+c-u
            i1 = SURVIVAL*.5+.6-f1
            f2 = .595+(1. if early else SURVIVAL)*u-k
            i2 = SURVIVAL*i1+.6-f2
            mid, _, _ = printed(i1, i2, 0.)
            witness = solve_lp(x, 0, (mid, mid), early, False, fixed=(c, u, k))
            self.assertEqual(witness.status, 0)
            np.testing.assert_allclose(witness.x[-4:], [f1, f2, i1, i2], atol=1.e-12)
            lhs, coef = goods.constraints(x, early, False)
            margin = (lhs @ [c, u, k]-coef @ mid)[0]
            np.testing.assert_allclose(margin[-7:-5], [-BAND, -BAND], atol=1.e-12)
            np.testing.assert_allclose(margin[-2:], [-BAND, -BAND], atol=1.e-12)
            self.assertAlmostEqual(margin[-3], k-(i2-.2))
            self.assertAlmostEqual(margin[-8], (0. if early else u)-(i1-.2))
            if k:
                lhs, coef = goods.constraints(x, early, True)
                self.assertGreater((lhs @ [c, u, k]-coef @ mid).max(), .06)

    def test_complete_prefix_window_reproduces_zero_legacy_bound(self):
        x = panel(64)
        baseline = goods.window(x, printed(.5, .5))
        inherited = goods.window(x, printed(.5, .45))
        for permission in ('late_clear', 'either_clear', 'late_carry', 'either_carry'):
            self.assertEqual(baseline[permission], dict(no_old=1., envelope=1., printed=1., shared=1.))
            self.assertEqual(inherited[permission], dict(no_old=0., envelope=1., printed=1., shared=1.))
    def test_sibling_subset_needs_one_u_even_when_c_intervals_overlap(self):
        lhs = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
        rhs = np.tile([-.125, .5, -.125, .5], (8, 1))
        rhs[0] = [-.125, .25, 0., 0.]
        rhs[1] = [-.125, .25, -.25, .25]
        rhs[2] = [-.25, .25, 0., 0.]
        ok, lo, hi = goods.sibling_ranges(lhs, rhs)
        # Bit masks 1 and 2 work separately; mask 3 has no common u.
        self.assertTrue(ok[0, 0])
        self.assertTrue(ok[0, 1])
        self.assertFalse(ok[0, 2])
        # Mask 5 shares a single edge point and keeps it in the envelope.
        self.assertTrue(ok[0, 4])
        self.assertEqual(lo[0, 4], .25)
        self.assertEqual(hi[0, 4], .25)

    def test_common_c_envelope_unions_regimes_without_merging_origins(self):
        def group():
            return (np.zeros((16, 255), dtype=bool), np.zeros((16, 255)), np.zeros((16, 255)))

        def add(g, prefix, size, lo, hi):
            mask = (1 << size)-2
            g[0][prefix, mask], g[1][prefix, mask], g[2][prefix, mask] = True, lo, hi

        late, advance = group(), group()
        for origin, offset in enumerate((0., .5)):
            for j in range(8):
                prefix = 8*origin+j
                add(late, prefix, 6 if j % 2 == 0 else 3, offset+.125, offset+.25)
                add(advance, prefix, 7 if j % 2 == 1 else 2, offset+.25, offset+.375)

        def enumerate_endpoints(arms):
            total = 0
            for origin in range(2):
                first = range(8*origin, 8*(origin+1))
                choices = [[(int(goods.SIZE[k]), lo[i, k], hi[i, k])
                            for ok, lo, hi in arms for k in np.flatnonzero(ok[i])] for i in first]
                points = {z for cs in choices for _, l, h in cs for z in (l, h)}
                total += max(sum(max((n for n, l, h in cs if l <= c <= h), default=0)
                                 for cs in choices) for c in points)
            return total

        # The best C is the common closed endpoint in each origin, and
        # the preferred regime differs by observed first-month shock.
        self.assertEqual(goods.common([late]), 2*(4*6+4*3))
        self.assertEqual(goods.common([late, advance]), 2*(4*6+4*7))
        self.assertEqual(goods.common([late, advance]), enumerate_endpoints((late, advance)))


if __name__ == '__main__':
    unittest.main()
