"""Synthetic checks of two-date free-stock bounds and the pooled order sign."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_pool_ceiling as ceiling
from scripts.lc_evidence import dispatch_pool_order as pool


def sample():
    rng = np.random.default_rng(801)
    z = dict(Q=2.4, free=.32, loss=.99, late=.25, pickup_r=.09375,
             advance_share=.25, share=.5, u=1.3, storage_linear=.02,
             alpha_c=.10, alpha_s=.20, flex_star=.45, flex_k=.75,
             adjustment_c=.15, C=12., Cprev=12., C1=rng.uniform(11.8, 12.2, 8),
             spotref=.5, pref=.65, E05=0., E20=0., E201=np.zeros(8),
             advance=.75, q_point1=np.full(8, .18), free_prev1=np.full(8, .32))
    stages = []
    for s, parent, shape in [('1', '', (8,)), ('2', '1', (8, 8))]:
        z['prob'+parent] = np.full(shape, .125)
        z['M_D'+parent] = rng.uniform(.6, 1.5, shape)
        z['P'+s] = rng.uniform(.7, 1.3, shape)
        z['point'+s] = z['P'+s]+.03
        z['Q'+s] = rng.uniform(.92, 1.1, shape)
        z['free'+s] = rng.uniform(.16, .23, shape)
        z['picked'+s] = rng.uniform(.25, .4, shape)
        z['batch'+s] = rng.uniform(.24, .31, shape)
        prev = z['free'] if s == '1' else z['free1'][:, None]
        z['flex'+s] = .99*prev+z['Q'+s]-z['batch'+s]-z['free'+s]
        toll = .5*z['batch'+s]
        own = (z['Q'+s]-toll)[..., None]*np.array([.5, .3, .2])
        installed = own+rng.uniform(.02, .15, own.shape)
        levels = dict(own=own, installed=installed, toll=toll, q=z['Q'+s],
                      batch=z['batch'+s], free=z['free'+s], flex=z['flex'+s])
        stages.append({k: a/z['Q'] for k, a in levels.items()})
    z['Cprev'] += pool.order.eval_order(z, z['flex1'], z['flex2'])/z['adjustment_c']
    return z, *stages


class PoolCeilingTests(unittest.TestCase):
    def test_direct_two_stock_formula_and_common_denominator(self):
        z, a, b = sample()
        floor = np.linspace(0., .67, 8)
        result = ceiling.ceiling(z, a, b, floor)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['floor_conflicts'], 0)
        self.assertLess(result['error'], 1.e-13)
        self.assertEqual(result['tol'], pool.order.identity(z)['tol'])
        x = .99*.32+2.4*(a['installed'].sum(-1)+a['toll']-a['batch'])
        U = 1.3*np.maximum(.5*(.18+x)-.99*.32, 0.)
        for name, first in [('lower', np.zeros(8)), ('lower_floor', floor)]:
            y = .99*(x-first)[:, None]+2.4*(b['installed'].sum(-1)+b['toll']-b['batch'])
            v1 = z['P1']+.75*np.maximum(x-.45, 0.)
            v2 = z['P2']+.75*np.maximum(y-.45, 0.)
            self.assertAlmostEqual(result[name], pool._queue(z, v1, v2, U), places=13)
        delta = .99*.75*(.25+.99*.09375)
        w = z['M_D']/8.*(z['M_D1']/8.).sum(1)
        self.assertAlmostEqual(result['lower_floor']-result['lower'], delta*(w@floor), places=13)

    def test_joint_allocations_stay_between_lower_and_upper(self):
        z, a, b = sample()
        floor = np.full(8, .24)
        result = ceiling.ceiling(z, a, b, floor)
        high = pool.bounds(z, np.ones(8, bool), np.ones((8, 8), bool),
                           floor, np.zeros((8, 8)))
        self.assertLessEqual(result['lower_floor'], high['pooled'])
        rng = np.random.default_rng(100)
        for _ in range(12):
            x = rng.uniform(floor, .99*z['free']+z['Q1']-z['batch1'])
            stock = .99*z['free']+z['Q1']-z['batch1']-x
            y = rng.uniform(.05, .99*stock[:, None]+z['Q2']-z['batch2'])
            u = 1.3*np.maximum(.5*(.18+x)-.99*.32, 0.)
            xi = pool._queue(z, z['P1']+.75*np.maximum(x-.45, 0.),
                             z['P2']+.75*np.maximum(y-.45, 0.), u)
            self.assertLessEqual(result['lower_floor'], xi)
            self.assertLessEqual(xi, high['tight'])

    def test_no_floor_and_zero_receipt_relaxation(self):
        z, a, b = sample()
        out = ceiling.ceiling(z, a, b, np.zeros(8))
        self.assertEqual(out['lower_floor'], out['lower'])
        # Values can fall below P at a corner. This raises the order residual.
        service = 1.3*np.maximum(.5*z['q_point1']-.99*z['free'], 0.)
        corner = pool._queue(z, .5*z['P1'], .1*z['P2'], service)
        self.assertGreater(corner, out['lower'])

    def test_conflicts_do_not_impose_negative_carry(self):
        z, a, b = sample()
        cap = .99*z['free']+z['Q']*(a['installed'].sum(1)+a['toll']-a['batch'])
        floor = np.zeros(8)
        floor[3] = cap[3]+2.
        out = ceiling.ceiling(z, a, b, floor)
        self.assertEqual(out['floor_conflicts'], 1)
        floor[3] = cap[3]
        check = ceiling.ceiling(z, a, b, floor)
        self.assertAlmostEqual(out['lower_floor'], check['lower_floor'], places=14)

    def test_invalid_units_shapes_and_negative_floor(self):
        z, a, b = sample()
        for bad in (-np.ones(8), np.zeros(7), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                ceiling.ceiling(z, a, b, bad)
        with self.assertRaises(ValueError):
            ceiling.ceiling(z, a, dict(b, q=b['q']*z['Q']), np.zeros(8))
        with self.assertRaises(ValueError):
            ceiling.ceiling(z, a, dict(b, installed=b['own']*.9), np.zeros(8))


if __name__ == '__main__':
    unittest.main()
