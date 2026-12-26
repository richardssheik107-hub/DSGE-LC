"""Synthetic balances only. Verify #595 against independently formulated LPs."""
import unittest
from tests.lc_live_highs import setUpModule  # Isolate the process-wide HiGHS scheduler.

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import delivery_lag_ownership as m


def columns(*rows):
    return tuple(np.array(rows, dtype=float).T)


# A, opening, closing, protected at both dates, scheduled, flexible, loss
BASE = (1., 1., .9, .6, .2, .55, .45, .1)


def solve(*rows, y=1., b=0., tau=.25):
    return m.assess(*columns(*rows), y, b, tau)


class OwnershipTest(unittest.TestCase):
    def test_interior_fraction_and_separate_endpoints(self):
        # Full = -.1, client = 0, free = .3, same spans [-.1,.3], separate [-.3,.5].
        r = solve(BASE)
        self.assertEqual([r[k+'_level'] for k in m.KINDS], [0, 1, 0, 1, 1])
        self.assertEqual([r[k+'_direction'] for k in m.KINDS], [0, 1, 0, 1, 1])
        for b, hits in ((.15, [0, 0, 0, 1, 1]), (.45, [0, 0, 0, 0, 1]),
                        (-.25, [0, 0, 0, 0, 1]), (.6, [0, 0, 0, 0, 0])):
            r = solve(BASE, b=b)
            self.assertEqual([r[k+'_level'] for k in m.KINDS], hits)

    def test_matching_production_requires_shared_weights(self):
        # At y=1 only the half mixture works. Each endpoint alone would allow
        # a different change, but both have zero protected balance.
        low = (.5, 1., .7, 0., 0., .3, .4, .1)
        high = (1.5, 1., 1.5, 0., 0., .5, .4, .1)
        self.assertEqual(solve(low, high, b=.1)['full_level'], 1)
        wrong = solve(low, high, b=-.3)
        self.assertEqual(wrong['separate_level'], 0)
        self.assertEqual(wrong['separate_direction'], 0)
        # Enumerate straddling pairs even when an exact-output row is present.
        self.assertEqual(solve(low, BASE, high, b=.06)['full_level'], 1)
        self.assertEqual(solve(low, high, b=.5, y=1.5)['full_level'], 1)

    def test_repeated_outputs_and_no_interval_expansion(self):
        higher = (1., 1., 1.2, .1, .1, .4, .3, .1)
        self.assertEqual(solve(BASE, higher, BASE, b=.1)['full_level'], 1)
        for y in (np.nextafter(1., 0.), np.nextafter(1., 2.)):
            flags = solve(BASE, higher, y=y, b=.95)
            self.assertEqual(flags, dict.fromkeys(m.KEYS, 0))

    def test_common_and_client_endpoints(self):
        for tau, name in ((0., 'full'), (1., 'free')):
            for b in (-.1, 0., .3):
                r = solve(BASE, tau=tau, b=b)
                for suffix in ('_direction', '_level'):
                    self.assertEqual(r['client'+suffix], r[name+suffix])
        constant = (1., 1., 1., .5, .5, .5, .5, 0.)
        r = solve(constant, b=-.2)
        self.assertEqual(r['same_direction'], 0)
        self.assertEqual(r['separate_direction'], 1)

    def test_fixed_production_floors_and_nonseparable_minima(self):
        # Neither separate minimum is informative. scheduled + loss is .6 on both rows.
        a = (1., 1., 1., 0., 0., .1, .4, .5)
        b = (1., 1., 1., 0., 0., .6, .4, 0.)
        r = solve(a, b, b=.5)
        self.assertEqual((r['scheduled_floor'], r['flexible_floor']), (1, 0))
        both = solve(BASE, b=.75)
        self.assertEqual((both['scheduled_floor'], both['flexible_floor']), (1, 1))
        low = (.5, 1., 1., 0., 0., .2, .3, 0.)
        high = (1.5, 1., 1., 0., 0., .3, 1.2, 0.)
        only = solve(low, high, b=.4)
        self.assertEqual((only['scheduled_floor'], only['flexible_floor']), (0, 1))

    def test_direction_and_level_bands_are_distinct(self):
        flat = (1., 1., 1., 0., 0., .4, .6, 0.)
        for b in (-m.EPS, m.EPS):
            r = solve(flat, b=b)
            self.assertEqual((r['full_direction'], r['full_level']), (1, 1))
        tiny = (1., 0., 1.5*m.EPS, 0., 0., 1.-1.5*m.EPS, 0., 0.)
        r = solve(tiny, b=m.EPS)
        self.assertEqual((r['full_direction'], r['full_level']), (0, 1))
        self.assertEqual(solve(flat, b=2*m.EPS)['full_direction'], 0)
        # Strict floor comparison, with y-b exactly zero.
        edge = (1., 1., 1., 0., 0., m.EPS, 1.-m.EPS, 0.)
        self.assertEqual(solve(edge, b=1.)['scheduled_floor'], 0)

    def test_invalid_shapes_types_flows_and_parameters(self):
        for invalid in ([], np.array([]), np.array([1]), np.array([1j]), np.array([[1.]]),
                        np.array([np.nan]), np.ones(2)):
            with self.assertRaises(ValueError):
                m.assess(invalid, *columns(BASE)[1:], 1., 0., .5)
        for kwargs in (dict(y=True), dict(b=np.inf), dict(tau=-.01), dict(tau=1.01),
                       dict(tau=np.array([.5]))):
            with self.assertRaises(ValueError):
                solve(BASE, **kwargs)
        for j, value in ((3, 1.1), (4, .95), (5, -.1), (7, 1.1)):
            row = list(BASE)
            row[j] = value
            with self.assertRaises(ValueError):
                solve(row)
        # Opposite errors must not cancel even if production is out of range.
        with self.assertRaisesRegex(ValueError, 'conservation'):
            solve((*BASE[:-1], .09), (*BASE[:-1], .11), y=2.)

    def test_validate_aggregates_and_reject_tampering(self):
        rows = [solve(BASE, b=b) for b in (0., .45, .75)]
        counts = {k:sum(r[k] for r in rows) for k in m.KEYS}
        m.validate(counts, 3)
        m.validate(dict.fromkeys(m.KEYS, 0), 0)
        for changes in (dict(extra=0), dict(same_level=0), dict(separate_direction=0),
                        dict(feasible=4), dict(free_level=True), dict(client_level=-1),
                        dict(flexible_floor=2, feasible=1), dict(scheduled_floor=1.)):
            with self.assertRaises(ValueError):
                m.validate(dict(counts, **changes), 3)
        with self.assertRaises(ValueError):
            m.validate({}, 3)

    def test_vertices_against_independent_linear_programs(self):
        rng = np.random.default_rng(595)
        for n in (8, 64):
            a = rng.uniform(.5, 1.5, n)
            y = float(np.mean(a))
            data = rng.uniform(-.5, 1., (n, 5))
            points = m.vertices(a, y, data)
            eq = np.vstack([a, np.ones(n)])
            for c in np.eye(5):
                for sign in (-1., 1.):
                    lp = linprog(sign*data@c, A_eq=eq, b_eq=[y, 1.], bounds=(0., None), method='highs')
                    self.assertTrue(lp.success)
                    self.assertAlmostEqual(lp.fun, float(np.min(sign*points@c)), places=9)
