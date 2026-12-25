"""Dimension, sign and corner checks plus optional read-only checkpoint verification."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_floor_verify as vf


class InventoryTests(unittest.TestCase):
    def test_units(self):
        quantity = np.array([.01, 0., 1., 0.])
        price = np.array([.04, .03, 0., -.03])
        normalized, raw = vf.kkt(quantity, price, .1, 10.)
        np.testing.assert_allclose(normalized, [.004, 0., 0., -.003])
        # In the first row price binds despite a smaller absolute quantity.
        np.testing.assert_allclose(raw, [.04, 0., 0., -.03])
        self.assertEqual(vf.validity(quantity[1:3], price[1:3]), 0.)
        self.assertAlmostEqual(vf.validity(quantity, price), .03)
        self.assertGreater(vf.validity(np.array([-.1]), np.array([0.])), 0.)

    def test_leaf_log_target(self):
        ref, anchor = .22, .25
        edge = np.log(ref/anchor)
        target = edge+np.array([-.02, 0., .01])
        bound, actual = vf.projected(target, anchor, ref)
        self.assertAlmostEqual(edge, bound)
        np.testing.assert_allclose(actual, [0., 0., ref*np.expm1(.01)], atol=1.e-15)
        gap = np.log((ref+actual)/anchor)-target
        np.testing.assert_allclose(gap, [.02, 0., 0.], atol=1.e-15)
        self.assertLess(vf.validity(actual, gap), 1.e-14)

    def test_producer_income_at_zero_and_interior(self):
        # Price-taking two-period perturbation. Survival applies to physical
        # carry and urgency, never to the next target-adjustment derivative.
        p = SimpleNamespace(inventory_survival=.9, storage_linear=.04, storage_quadratic=.2,
                            gamma=[1., 2., 1., 1.], beta=.98)
        m = SimpleNamespace(p=p, share=.4, u=.6, e=0., late=0., factor=4., qref=2.,
                            c0=SimpleNamespace(spot=1., q=2.), prob=np.full(16, 1/16))
        x, y = np.zeros((2, 27)), np.zeros((32, 27))
        x[:, 18] = .1
        current = np.array([0., .15])
        after = np.tile([.2, 0.], 16)
        y[:, 18] = np.repeat(current, 16)
        consumption = np.ones((32, 4))
        consumption[::2, 1] = 2.
        f = dict(inv=after, spot=np.tile([1.1, .9], 16), c=np.ones(32),
                 consumption=consumption, q=np.full(32, 2.))
        f['U'] = m.u*(.4*(2.-after)-.6*.9*y[:, 18])
        z = dict(inv=current, spot=np.array([3., .1]), bond_price=np.full(2, .98*.625),
                 forward=np.full(2, (.25*1.1+.9)/1.25), q=np.full(2, 2.), c=np.ones(2),
                 consumption=np.ones((2, 4)), U=m.u*(.4*(2.-current)-.6*.9*.1))
        gap, zeros, component, checks = vf.carry(m, x, z, y, f)
        expected = z['spot']+.04+.2*current+2*(current-.1)-.4*z['U']
        for pr, spot, inv in ((.98*.125, 1.1, .2), (.98*.5, .9, 0.)):
            next_rush = .6*(.4*(2.-inv)-.6*.9*current)
            expected -= pr*(.9*spot+.9*.6*next_rush+2*(inv-current))
        self.assertGreater(gap[0], 0.)
        self.assertLess(gap[1], 0.)
        np.testing.assert_allclose(gap, expected, rtol=0., atol=1.e-14)
        np.testing.assert_array_equal(zeros.sum(1), [8, 8])
        np.testing.assert_allclose(component, .98*current/z['spot'])
        self.assertLess(max(checks.values()), 1.e-10)


def local(run, live, depth):
    for closure in ('worker', 'shared'):
        t = vf.src.Floor(run, live/'双标尺A', 5, 6, closure)
        folder = live/f'库存底线A/c006/{closure}/d{depth}/direct'
        result = vf.verify(t, folder)
        vf.require(result['verified'] and result['full_branches'] == 16*(8**depth-1)//7,
                   'Stored quantities and conditional support')
        if depth == 4:
            leaf = result['levels'][-1]
            vf.require(result['interior_zeros'] == 0 and leaf['both'] == leaf['zero'] == 32
                       and leaf['zero_physical'] == 0 and leaf['gap_unit'] == 'terminal_log',
                       'Terminal stock projection and protected units')
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, nargs=2)
    parser.add_argument('--depth', type=int, default=4)
    args, rest = parser.parse_known_args()
    if args.local:
        local(*args.local, args.depth)
    else:
        unittest.main(argv=[__file__, *rest])
