from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_carry_bounds as carry


def case(**overrides):
    values = dict(qlo=0., qhi=4., slo=0., shi=3., plo=0., phi=0., floor=0., cap=4.,
                  offset=0., slope=1., rush=0., shift=0., gtol=.25, itol=0.)
    return dict(values, **overrides)


def batch(*cases):
    return {name: np.asarray([row[name] for row in cases]) for name in carry.FIELDS}


def enumerated(row):
    # With integer quantity bounds, the physical polytope and its split at
    # the rush kink have integer vertices. Enumerating the grid therefore
    # captures the extrema of every affine piece without the vector formula.
    coordinates = [range(int(row[a]), int(row[b]) + 1) for a, b in
                   (('qlo', 'qhi'), ('slo', 'shi'), ('plo', 'phi'))]
    values, near = [], []
    for q, s, p in product(*coordinates):
        i = s - row['floor']
        if i < 0 or s - q > row['cap']:
            continue
        g = p + row['offset'] + row['slope'] * i - row['rush'] * max(q - s + row['shift'], 0.)
        values.append(g)
        if i <= row['itol']:
            near.append(g)
    if not values:
        return False, False, False, False, 0.
    lo, hi = min(values), max(values)
    tol = row['gtol']
    move_into_band = max(-tol - hi, lo - tol, 0.)
    distance = min(move_into_band, max(-tol - max(near), 0.)) if near else move_into_band
    return True, distance == 0., distance > 0. and lo > tol, distance > 0. and hi < -tol, distance


class CarryBoundsTests(unittest.TestCase):
    def test_reachable_gradient_and_exact_distance_on_both_sides(self):
        cases = [case(slo=1., qlo=1., qhi=4., cap=0., shift=2., rush=2.),
                 case(slo=1., offset=1.), case(slo=1., offset=1., itol=1.),
                 case(slo=1., shi=1., plo=-2., phi=2.), case(slo=1., qhi=0., cap=0.)]
        result = carry.bounds(batch(*cases))
        np.testing.assert_array_equal(result['base'], [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(result['low'], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(result['high'], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(result['ok'], [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(result['distance'], [.75, 1.75, 0., 0., 0.])

    def test_closed_stock_and_gradient_faces(self):
        # Point boxes test equality at both gradient tolerances and equality
        # at the allowed inventory level even with a high positive gradient.
        point = dict(qlo=2., qhi=2., slo=1., shi=1., cap=-1.)
        cases = [case(**point, offset=-1.25), case(**point, offset=-.75),
                 case(**point, offset=0., itol=1.), case(**point, offset=0., itol=.99),
                 case(**point, offset=-1., gtol=0.)]
        result = carry.bounds(batch(*cases))
        np.testing.assert_array_equal(result['base'], np.ones(len(cases), dtype=bool))
        np.testing.assert_array_equal(result['ok'], [True, True, True, False, True])
        np.testing.assert_array_equal(result['distance'], [0., 0., 0., .75, 0.])

    def test_rounded_sum_cannot_hide_a_stock_or_cap_violation(self):
        inside = np.nextafter(.04, 0.)
        cases = [case(slo=.04, shi=.04, floor=.03, itol=.01, offset=1.),
                 case(slo=inside, shi=inside, floor=.03, itol=.01, offset=1.),
                 case(slo=.04, shi=.04, qhi=.03, cap=.01),
                 case(slo=inside, shi=inside, qhi=.03, cap=.01)]
        result = carry.bounds(batch(*cases))
        np.testing.assert_array_equal(result['base'], [True, True, False, True])
        np.testing.assert_array_equal(result['ok'], [False, True, False, True])
        np.testing.assert_array_equal(result['high'], [True, False, False, False])

    def test_cross_checks_integer_vertices_on_both_rush_regions(self):
        rng = np.random.default_rng(676)
        cases = []
        for _ in range(300):
            q0, q1, s0, s1, p0, p1 = rng.integers(-3, 5, 6)
            cases.append(case(qlo=min(q0, q1), qhi=max(q0, q1), slo=min(s0, s1), shi=max(s0, s1),
                              plo=min(p0, p1), phi=max(p0, p1), floor=rng.integers(-3, 4),
                              cap=rng.integers(-3, 4), offset=rng.integers(-5, 6), slope=rng.integers(1, 4),
                              rush=rng.integers(0, 4), shift=rng.integers(-3, 4), itol=rng.integers(0, 3)))
        result = carry.bounds(batch(*cases))
        reference = np.array([enumerated(row) for row in cases])
        for i, key in enumerate(('base', 'ok', 'high', 'low', 'distance')):
            np.testing.assert_array_equal(result[key], reference[:, i])
        self.assertTrue(all(result[key].any() for key in ('base', 'ok', 'high', 'low')))

    def test_invalid_boxes_and_misaligned_numeric_inputs(self):
        cases = [case(qlo=1., qhi=0.), case(slo=2., shi=1.), case(plo=1., phi=0.), case(floor=4.)]
        invalid = carry.bounds(batch(*cases))
        self.assertTrue(all(not v.any() for v in invalid.values()))
        self.assertTrue(all(v.shape == (0,) for v in carry.bounds(batch()).values()))
        for changes in (dict(slope=[0.]), dict(rush=[-.1]), dict(itol=[-.1]), dict(gtol=[-.1]),
                        dict(cap=[np.inf]), dict(shift=[np.nan]), dict(qlo=[[0.]]), dict(phi=[1j])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                carry.bounds(dict(batch(case()), **changes))
