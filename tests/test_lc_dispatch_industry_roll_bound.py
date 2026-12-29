"""Synthetic two-date and same-code checks, without historical prices."""
import json
import math
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence.dispatch_industry_roll_bound import bounds


def _lp(f, w, t, b, r, radius, basis=True, move=True):
    """Independent price-level formulation with free P1,P2,H and eight quotes.

    P0=1, g1=.04, g2=-.03. The nonflat basis here has |b|>.01.
    """
    p, q, h, *rows = np.eye(11)
    x = rows[t]
    a = [p, -p, q-np.exp(-.02)*p, np.exp(-.04)*p-q]
    c = [np.exp(.05), -np.exp(.03), 0., 0.]
    if basis:
        a += [x-np.exp(b+.01)*q, np.exp(b-.01)*q-x]
        c += [0., 0.]
    if move:
        a += [x-np.exp(r+.01)*h, np.exp(r-.01)*h-x]
        c += [0., 0.]
    err = h-w@rows/w.sum()
    a += [err, -err]
    c += [1.e-8, 1.e-8]
    box = [(0., None)]*3 + list(zip(f*np.exp(-radius)-2.e-8, f*np.exp(radius)+2.e-8))
    answer = linprog(np.zeros(11), A_ub=a, b_ub=c, bounds=box, method='highs',
                     options={'primal_feasibility_tolerance': 1.e-10})
    if answer.status not in (0, 2):
        raise AssertionError(answer.message)
    return answer.success


class RollBoundTests(unittest.TestCase):
    def run_case(self, **args):
        params = dict(opening=1., spot=(0., 0.), basis=0., move=0.,
                      forward=np.ones(8), weights=np.ones(8), t=3)
        result = bounds(**dict(params, **args))
        json.dumps(result, allow_nan=False)
        return result

    def test_common_spot_and_sign_closure(self):
        base = self.run_case()
        self.assertTrue(base['basis'] and base['move'] and base['joint'])
        self.assertEqual((base['lower'], base['upper']), (0., 0.))
        r = self.run_case(spot=(.004, -.002))
        self.assertAlmostEqual(math.log(r['p2_lo']), -.012+1.e-10, places=14)
        self.assertAlmostEqual(math.log(r['p2_hi']), .014-1.e-10, places=14)
        self.assertFalse(self.run_case(spot=(.004, -.002), p2=np.exp(.016))['spot_ok'])
        self.assertFalse(self.run_case(p2=1.+3.e-10)['spot_ok'])
        self.assertFalse(self.run_case(basis=.003, forward=np.full(8, .999))['basis'])
        self.assertTrue(self.run_case(move=-.009)['move'])

    def test_joint_requires_one_selected_quote_and_absolute_errors(self):
        # x may approach the upper quote boundary for the move, whereas
        # the flat basis forces it close to 1. H may deviate by 1e-8.
        a = self.run_case(move=.01+3.5e-8, p2=1.)
        self.assertTrue(a['basis'] and a['move'])
        self.assertFalse(a['joint'])
        self.assertGreater(a['lower'], 0.)
        self.assertLess(a['upper']-a['lower'], 1.e-11)
        self.assertTrue(self.run_case(move=.01+2.5e-8, p2=1.)['joint'])
        self.assertFalse(self.run_case(move=.01+5.e-8, p2=1.)['move'])

    def test_analytic_radius_and_point(self):
        price = np.exp(.19)
        r = self.run_case(basis=.20, move=np.log(price/((price+7)/8)), p2=1.)
        self.assertFalse(r['joint'])
        exact = np.log(price-2.e-8)
        self.assertLessEqual(r['lower'], exact)
        self.assertGreaterEqual(r['upper'], exact)
        self.assertLess(r['upper']-r['lower'], 1.e-11)
        # The address can change P2; a particular otherwise valid witness cannot.
        cfg = dict(spot=(.03, -.03), basis=.021)
        self.assertTrue(self.run_case(**cfg)['joint'])
        self.assertFalse(self.run_case(**cfg, p2=1.)['joint'])

    def test_extreme_weight_and_unreachable_return(self):
        w = np.ones(8)
        w[3] = 1000.
        r = self.run_case(move=.20, weights=w)
        self.assertFalse(r['joint'])
        self.assertIsNone(r['upper'])
        # An error in H1 is material for small quotes. With a very large
        # desired ratio the best positive x can be the lower endpoint.
        r = self.run_case(move=.40, weights=w, forward=np.full(8, 3.e-8))
        self.assertTrue(r['move'])
        self.assertFalse(r['joint'])

    def test_price_lp_and_permutation(self):
        gen = np.random.default_rng(873)
        for t in range(8):
            w = gen.uniform(.2, 1.3, size=8)
            f = gen.uniform(.85, 1.15, size=8)
            b = (-1)**t*.04
            r = float(gen.uniform(-.2, .2))
            args = dict(spot=(.04, -.03), basis=b, move=r)
            out = self.run_case(weights=w, forward=f, t=t, **args)
            perm = gen.permutation(8)
            other = self.run_case(weights=w[perm]*4, forward=f[perm],
                                  t=np.flatnonzero(perm == t)[0], **args)
            self.assertEqual(out, other)
            for key in ('basis', 'move', 'joint'):
                self.assertEqual(out[key], _lp(f, w, t, b, r, 0.,
                                               basis=key != 'move', move=key != 'basis'))
            self.assertLess(out['upper']-out['lower'], 1.e-11)
            self.assertTrue(_lp(f, w, t, b, r, out['upper']+1.e-6))
            if out['lower'] > 1.e-6:
                self.assertFalse(_lp(f, w, t, b, r, out['lower']-1.e-6))

    def test_bad_inputs(self):
        for cfg in (dict(forward=np.ones(7)), dict(weights=np.zeros(8)), dict(t=True),
                    dict(t=8), dict(p2=-1.), dict(opening=0.), dict(spot=(0.,)),
                    dict(basis=np.nan), dict(move=np.inf)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                self.run_case(**cfg)
