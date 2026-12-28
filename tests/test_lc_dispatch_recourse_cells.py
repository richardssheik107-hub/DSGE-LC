"""Synthetic ownership and dedicated-capacity checks for #701."""

import unittest

import numpy as np

from scripts.lc_evidence import dispatch_recourse_cells as recourse
from tests.test_lc_dispatch_capacity_supply import fixture


def ledger(batch=None, deferred=None):
    t, x, z = fixture(deferred)
    if batch is not None:
        m = t.m
        own = (4., 2., 3.)
        activity = 20.
        toll = m.tau * batch * m.mix
        x[1, 19] = (batch - 4./3.)/(1.-m.e)
        z['due'][1] = x[1, 19]
        z['batch_new'][1] = batch
        z['toll'][1] = toll.sum()
        z['q'][1] = sum(own) + toll.sum()
        z['unassigned'][1] = z['q'][1] - batch
        z['space'][1, :3] = activity*m.other - own
        z['space'][1, 3:] = activity*m.ded*m.mix - toll
        for i, route in enumerate(('sc', 'mica', 'salt')):
            z['a_' + route][1] = activity
            z['toll_' + route][1] = toll[i]
            z['q_' + route][1] = own[i] + toll[i]
    z['committed_own'] = z['batch_new'] - z['toll']
    return t, x, z


class RecourseCellsTests(unittest.TestCase):
    def test_ore_levels_dedicated_headroom_and_route_projections(self):
        t, x, z = ledger(batch=14.)
        out = recourse.cells(t, x, z)
        expected = dict(opening=[[2., .5]]*2, arrivals=[[5., 3.], [3., 4.5]],
                        use=[[4., 2.]]*2, closing=[[3., 1.5], [1., 3.]],
                        room=[[17./12., 17./24.], [1.5, .75]],
                        lower=[[0., 0.], [2., 0.]], upper=[[13./6., 2.], [4., 2.]],
                        own=[[4., 2.]]*2, unassigned=[[41./6.]*2, [2.]*2])
        self.assertEqual(out.keys(), expected.keys())
        for key, value in out.items():
            self.assertIsInstance(value, np.ndarray)
            self.assertEqual(value.shape, (2, 2))
            np.testing.assert_allclose(value, expected[key], rtol=0., atol=1.e-12)
        self.assertGreater(out['upper'][0].sum(), z['committed_own'][0])

    def test_held_product_does_not_enter_new_contract_capacity(self):
        t, x, z = ledger()
        expected = recourse.cells(t, x, z)
        z.update(held=np.full(2, 6.), held_old=np.full(2, 7.))
        for name, value in recourse.cells(t, x, z).items():
            np.testing.assert_array_equal(value, expected[name])

    def test_wrong_ownership_rejected(self):
        t, x, z = ledger()
        z['committed_own'][0] += .25
        with self.assertRaisesRegex(ValueError, 'New own contract output does not balance'):
            recourse.cells(t, x, z)

    def test_zero_unassigned_rejected(self):
        with self.assertRaisesRegex(ValueError, 'nonzero unassigned'):
            recourse.cells(*ledger(batch=18.))

    def test_deferred_batch_is_outside_the_D_scope(self):
        with self.assertRaisesRegex(ValueError, 'without rescheduling'):
            recourse.cells(*ledger(deferred=(np.array([.25, 0.]), np.zeros(2))))


if __name__ == '__main__':
    unittest.main()
