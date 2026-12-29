"""Synthetic checks for the CES levels, gradients and receiving kink."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_commit_ces as original
from scripts.lc_evidence import dispatch_commit_labor as model


def fixture():
    branch = np.linspace(0., 1., 9)
    p = dict(n=.37, h=1.22, s=.23, al=1.6, k=.55, star=.4,
             t0=np.log(.67+.14*branch), resource=np.log(.29+.2*branch),
             per=np.full(9, .3), base=np.full(9, .1))
    P = .39+.32*branch
    f = np.array([.22, .25, .27, .33, .35, .46, .49, .53, .61])
    Q = .82+.51*branch
    return p, P, f, Q


def native(p, P, f, Q):
    Y, wage, nonplant_labor = original.totals(dict(p, P=P), f)
    return Y-wage/(nonplant_labor+Q/p['al'])


class CommitLabor(unittest.TestCase):
    def test_matches_native_level_before_bills(self):
        p, P, f, Q = fixture()
        net, dP, df, dQ = model.labor(p, P, f, Q)
        np.testing.assert_allclose(net, native(p, P, f, Q), atol=1e-11, rtol=0.)
        for derivative in (dP, df, dQ):
            self.assertEqual(derivative.shape, (9,))
            self.assertTrue((derivative > 0).all())
        unchanged = model.labor(dict(p, per=np.full(9, 8.), base=np.full(9, 3.)), P, f, Q)
        np.testing.assert_array_equal(unchanged, (net, dP, df, dQ))

    def test_analytic_levels_against_centered_native_differences(self):
        p, *levels = fixture()
        _, *derivatives = model.labor(p, *levels)
        step = 1e-5
        for j, derivative in enumerate(derivatives):
            with self.subTest(coordinate=j):
                minus, plus = list(levels), list(levels)
                minus[j], plus[j] = levels[j]-step, levels[j]+step
                difference = (native(p, *plus)-native(p, *minus))/(2.*step)
                np.testing.assert_allclose(derivative, difference, atol=1e-7, rtol=4e-8)

    def test_left_derivative_at_receiving_kink(self):
        p, P, _, Q = fixture()
        star = np.full(9, p['star'])
        y, price, left, _ = model.labor(p, P, star, Q)
        right = model.labor(p, P, np.nextafter(star, np.inf), Q)[2]
        np.testing.assert_allclose(right, left+p['k']*price, atol=1e-12, rtol=0.)
        # Compare both one-sided derivatives to second-order native differences.
        step = 1e-5
        tangent_left = (3.*y-4.*native(p, P, star-step, Q)+native(p, P, star-2.*step, Q))/(2.*step)
        tangent_right = (-3.*y+4.*native(p, P, star+step, Q)-native(p, P, star+2.*step, Q))/(2.*step)
        np.testing.assert_allclose(left, tangent_left, atol=1e-7, rtol=4e-8)
        np.testing.assert_allclose(right, tangent_right, atol=1e-7, rtol=4e-8)
        self.assertTrue(np.all(right > left))

    def test_normal_inputs_keep_fast_newton_path(self):
        p, P, f, Q = fixture()
        with patch.object(model.replay, '_log_excess_output', side_effect=AssertionError):
            model.labor(p, P, f, Q)

    def test_small_labor_share_near_ratio_boundary(self):
        p, P, f, Q = fixture()
        p.update(n=.00001, h=.8)
        R = (P+p['k']*np.maximum(f-p['star'], 0.))*f/p['s']
        t = np.geomspace(1e-11, 10., 9)
        # Set the CES scale from a prescribed output/revenue ratio.
        p['resource'] = (p['n']*p['t0']+(1.-p['n'])*np.log(R)-p['s']*np.log(f)
                         -(p['n']*np.log(t)+(1.-p['n'])*np.log1p(t))/p['h'])
        wage = np.exp(p['t0'])*((1.+t)/t)**(1./p['h'])
        nonplant_labor = R*(p['n']+t)/wage
        expected = R*(1.+t)-wage/(nonplant_labor+Q/p['al'])
        actual = model.labor(p, P, f, Q)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=8e-11)

    def test_shape_and_positive_domains(self):
        p, P, f, Q = fixture()
        for args in ((p, P[:-1], f, Q), (p, P, 0.*f, Q), (p, P, f, -Q),
                     (dict(p, h=0.), P, f, Q), (dict(p, t0=p['t0'][:, None]), P, f, Q)):
            with self.subTest(shapes=[np.shape(x) for x in args[1:]]), self.assertRaises(ValueError):
                model.labor(*args)


if __name__ == '__main__':
    unittest.main()
