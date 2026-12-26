"""#599. Synthetic shared-boundary examples and an exhaustive small LP oracle."""
from copy import deepcopy
import unittest
from tests.lc_live_highs import setUpModule  # Isolate the process-wide HiGHS scheduler.

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import delivery_lag_chain as c


def run(h, r0, r1, b, links):
    return c.chain(*map(np.asarray, (h, r0, r1, b)), np.asarray(links, bool))


def oracle(h, r0, r1, b, links, test):
    """Enumerate subsets. One LP per subset, one unknown per calendar boundary."""
    n = len(h)
    starts = np.flatnonzero(~links).tolist()
    spells = [range(i, j) for i, j in zip(starts, starts[1:]+[n], strict=True)]
    width = n+len(spells)+1
    limits = []
    index = -1
    for i in range(n):
        index += int(not links[i])
        z = np.zeros(width)
        z[index:index+2] = [r0[i], -r1[i]]
        index += 1
        if test == 'direction' and abs(b[i]) > c.EPS:
            # Strict inequalities must allow a common strictly positive slack.
            z *= -np.sign(b[i])
            z[-1] = 1.
            limits.append([(z, np.sign(b[i])*h[i]-c.EPS)])
        else:
            center = b[i] if test == 'level' else 0.
            limits.append([(z, center+c.EPS-h[i]), (-z, h[i]-center+c.EPS)])
    possible = {0}
    for mask in range(1, 2**n):
        rows = [row for i in range(n) if mask & (1 << i) for row in limits[i]]
        a, y = zip(*rows, strict=True)
        lp = linprog(np.r_[np.zeros(width-1), -1.], A_ub=a, b_ub=y, bounds=(0., 1.),
                     method='highs', options={'primal_feasibility_tolerance':1.e-10,
                                              'dual_feasibility_tolerance':1.e-10})
        if lp.status not in (0, 2):
            raise AssertionError(lp.message)
        if lp.success and lp.x[-1] > 1.e-11:
            possible.add(mask)
    windows = [j+1-i for span in spells for i in span for j in range(i, span.stop)
               if sum(1 << k for k in range(i, j+1)) in possible]
    return dict(independent=sum(1 << i in possible for i in range(n)),
                segments=sum(sum(1 << k for k in span) in possible for span in spells),
                longest=max(windows, default=0), max_months=max(mask.bit_count() for mask in possible),
                all=int(2**n-1 in possible))


class LagChainTest(unittest.TestCase):
    def test_open_direction_and_closed_amount_touch_at_one_boundary(self):
        # First requires lambda > EPS, next lambda <= EPS. The amount intervals
        # share the closed singleton EPS when the first observation is -2*EPS.
        args = ([0., 0.], [0, 1], [1, 0])
        a = run(*args, [-2*c.EPS, 0.], [0, 1])
        self.assertEqual(a['direction'], dict(independent=2, segments=0, longest=1, max_months=1, all=0))
        self.assertEqual(a['level'], dict(independent=2, segments=1, longest=2, max_months=2, all=1))
        b = run(*args, [np.nextafter(-2*c.EPS, -np.inf), 0.], [0, 1])
        self.assertEqual(b['level']['all'], 0)
        self.assertEqual(run(*args, [-1., 0.], [0, 0])['direction']['all'], 1)

    def test_unit_interval_and_zero_coefficients(self):
        # A zero opening coefficient erases an incoming open endpoint. A zero
        # closing coefficient leaves the next share free.
        z = run([0., c.EPS, 0.], [0, 0, 1], [1, 0, 0], [-1., 0., 1.], [0, 1, 1])
        self.assertEqual(z['direction']['all'], 1)
        self.assertEqual(z['level']['all'], 1)
        for h, b in ((c.EPS, 1.), (-c.EPS, -1.)):
            bad = run([h], [0], [0], [b], [0])
            self.assertEqual(bad['direction'], dict.fromkeys(c.KEYS, 0))
        self.assertEqual(run([np.nextafter(c.EPS, np.inf)], [0], [0], [1.], [0])['direction']['all'], 1)

    def test_strict_upper_endpoint_and_flat_observations(self):
        # Rising first requires lambda < EPS. Rising second requires lambda > EPS.
        a = run([2*c.EPS, 0.], [0, 1], [1, 0], [1., 1.], [0, 1])
        self.assertEqual(a['direction']['independent'], 2)
        self.assertEqual(a['direction']['all'], 0)
        a = run([2*c.EPS, 0.], [0, 1], [1, 0], [1., c.EPS], [0, 1])
        self.assertEqual(a['direction']['all'], 1)

    def test_skip_middle_month_resets_two_boundaries(self):
        n = 7
        z = run([.31]*n, [1]*n, [1]*n, [-.2]*n, [0]+[1]*(n-1))
        self.assertEqual(z['direction'], dict(independent=7, segments=0, longest=3, max_months=6, all=0))
        self.assertEqual(z['level'], dict(independent=7, segments=0, longest=1, max_months=4, all=0))

    def test_month_gaps_break_windows_not_aggregate_coverage(self):
        z = run([0., 0., 0., 0.], [0, 1, 0, 1], [1, 0, 1, 0],
                [-.4, .4, -.9, 0.], [0, 1, 0, 1])
        self.assertEqual((z['n'], z['spells']), (4, 2))
        for test in c.TESTS:
            self.assertEqual(z[test], dict(independent=4, segments=1, longest=2, max_months=3, all=0))
        a = run([0]*22, [1]*22, [1]*22, [0]*22, [0]+[1]*10+[0]+[1]*10)
        self.assertEqual(a['direction'], dict(independent=22, segments=2, longest=11, max_months=22, all=1))

    def test_bad_input_and_structure(self):
        x = np.zeros(2)
        link = np.array([False, True])
        for bad in (np.zeros(0), np.zeros(1), np.zeros((2, 1)), np.ones(2, bool),
                    np.array([1j, 2j]), np.array([np.nan, 0]), np.array([0., -1.])):
            with self.assertRaises(ValueError):
                c.chain(x, bad, x, x, link)
        for bad in (np.array([True, False]), np.array([0, 1]), np.array([False])):
            with self.assertRaises(ValueError):
                c.chain(x, x, x, x, bad)
        z = c.chain(x, x, x, x, link)
        c.validate(z, 2, 1)
        for field, value in (('independent', 1), ('segments', 0), ('longest', 1),
                             ('max_months', 3), ('all', True), ('extra', 2)):
            bad = deepcopy(z)
            bad['direction'][field] = value
            with self.assertRaises(ValueError):
                c.validate(bad, 2, 1)
        with self.assertRaises(ValueError):
            c.validate(z, 2, 2)

    def test_exhaustive_independent_lp_control(self):
        rng = np.random.default_rng(599)
        for n in (4, 5, 6):
            h = rng.uniform(-.5, .5, n)
            r0, r1 = rng.uniform(.2, 1., (2, n))
            b = rng.uniform(-.4, .4, n)
            b[1] = 0.
            r0[2] = 0.
            r1[-1] = 0.
            links = np.ones(n, bool)
            links[0] = False
            links[3] = n == 6
            out = c.chain(h, r0, r1, b, links)
            for test in c.TESTS:
                self.assertEqual(out[test], oracle(h, r0, r1, b, links, test))
