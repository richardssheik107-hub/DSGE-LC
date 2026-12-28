"""Synthetic #679 dedicated lines on ordinary and deferred histories."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_reserve_slots as slots
from tests.test_lc_dispatch_capacity_rows import Sample


def example(defer=True):
    t = Sample(2)
    m = t.m
    m.ded, m.usable = .2, .9
    m.other = np.array([.25, .125, .425])
    m.shares = m.other+m.ded*m.mix
    X, V = (t.X, t.V) if defer else (t.x[2:], t.v[2:])
    x, y = X[:2]
    x[:, 4] = np.repeat(7.+np.arange(8)/10., 8)
    parent = dict(q=x[:, 4].copy())

    def layer(s, v):
        z = t.allocation(s, v)
        # Vary the binding route, target and child. No two next columns
        # have the same upper bound, so a transpose cannot pass unnoticed.
        idx = np.arange(len(s))
        hours = 14.+idx[:, None]/1000.+(idx[:, None]+np.arange(3))%3
        for name, a in zip(slots.supply.ROUTES, hours.T, strict=True):
            z['a_'+name] = a
        own = np.array([2., 1., 2.])
        z['space'] = np.column_stack((m.usable*hours*m.other-own,
                                      (m.usable*m.ded*hours-z['toll'][:, None])*m.mix))
        return s, z
    return t, parent, layer(x, V[0]), layer(y, V[1])


class ReserveSlots(TestCase):
    def test_line_minimum_in_common_parent_units_with_all_eight_future_columns(self):
        for deferred in (False, True):
            args = example(deferred)
            q = args[1]['q']
            n = len(q)
            result = slots.extra(*args)
            self.assertEqual(result['now'].shape, (n,))
            self.assertEqual(result['later'].shape, (n, 8))
            np.testing.assert_allclose(result['now'], .18*(14.+np.arange(n)/1000.)/q)
            expected = .18*(14.+np.arange(8*n).reshape(n, 8)/1000.)/q[:, None]
            np.testing.assert_allclose(result['later'], expected)
            self.assertTrue(np.all(np.diff(result['later'], axis=1) > 0.))
            self.assertFalse(np.allclose(q, args[2][1]['q']))

    def test_due_reversal_cannot_be_dropped_or_replace_another_branch(self):
        for cause in ('state', 'backlog', 'order', 'parent'):
            args = example()
            y, f = args[3]
            if cause == 'state':
                y[-1, 27] = 0.
            if cause == 'backlog':
                f['backlog'] = np.zeros(len(y))
            if cause == 'order':
                y[[0, 1]] = y[[1, 0]]
            if cause == 'parent':
                args[1]['q'] = args[2][1]['q']
            with self.subTest(cause=cause), self.assertRaises(ValueError):
                slots.extra(*args)

    def test_fixed_mix_and_no_pooling_dedicated_slack(self):
        args = example()
        t, _, _, (_, f) = args
        # This line accommodates the old batch without the carried lot
        # but cannot accept its assigned share once the backlog is paid.
        f['a_sc'][0] = 12.5
        f['space'][0, 0] = .9*12.5*t.m.other[0]-2.
        f['space'][0, 3] = (.9*.2*12.5-f['toll'][0])*t.m.mix[0]
        self.assertGreater(f['space'][0, 3:].sum(), 0.)
        self.assertLess(f['space'][0, 3], 0.)
        with self.assertRaises(ValueError):
            slots.extra(*args)
        args = example()
        args[0].m.mix *= .8
        with self.assertRaises(ValueError):
            slots.extra(*args)

    def test_signed_batch_can_touch_but_not_exceed_the_exact_ceiling(self):
        args = example()
        t, _, _, (_, f) = args
        for delta in (0., -1.e-6):
            a = f['toll'][0]/(t.m.ded*t.m.usable)+delta
            f['a_sc'][0] = a
            f['space'][0, 0] = .9*a*t.m.other[0]-2.
            f['space'][0, 3] = (.9*.2*a-f['toll'][0])*t.m.mix[0]
            if delta == 0.:
                got = slots.extra(*args)
                self.assertAlmostEqual(got['later'][0, 0]*args[1]['q'][0], f['toll'][0])
            else:
                with self.assertRaises(ValueError):
                    slots.extra(*args)
