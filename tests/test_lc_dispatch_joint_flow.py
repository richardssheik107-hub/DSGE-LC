"""Synthetic parent-child production and dispatch books for #656."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_joint_flow as flow


def fixture(j, pickup):
    X = [np.zeros((8 ** depth, 27)) for depth in range(5)]
    V = [np.zeros((8 ** depth, 32)) for depth in range(5)]
    parent, child = X[j - 1], X[j]
    n = len(parent)
    parent[:, 5] = 4. + np.arange(n)
    q0 = 20. + 4. * np.arange(n)
    c0 = 8. + np.arange(n)
    plan = q0 - 2.
    old = 2. + 0. * q0
    held0 = pickup * parent[:, 5]
    due = .75 * c0 + .25 * parent[:, 5]
    protected0 = due / 3.
    stock0 = old + protected0 + held0
    before = dict(q=q0, c=c0, planned=plan, due_next=due, inv=old, held=held0,
                  plant_stock=stock0, earmarked=protected0 / 2., client=protected0 / 2.,
                  q_sc=.5 * q0, q_mica=.25 * q0, q_salt=.25 * q0)

    def replicate(value):
        return np.repeat(value, 8)

    child[:, [4, 5, 17, 18, 19]] = np.column_stack([replicate(u) for u in (q0, c0, plan, old, due)])
    change = np.tile([4., -4., 2., -2., 1., -1., .5, -.5], n)
    q = replicate(q0) + change
    c = child[:, 5] + 2.
    due_next = .75 * c + .25 * child[:, 5]
    reserve = due_next / 3.
    held_old = replicate(held0)
    held = pickup * child[:, 5]
    picked = child[:, 19] - held + .75 * held_old
    flex = 8. + 0. * q
    plant = q + .75 * replicate(stock0) - picked - flex
    batch = .75 * child[:, 19] + reserve
    now = dict(q=q, c=c, due=child[:, 19].copy(), due_next=due_next, held=held, held_old=held_old,
               picked=picked, ds=flex, gate_out=picked + flex, plant_stock=plant,
               inv=plant - reserve - held, earmarked=reserve / 2., client=reserve / 2.,
               batch_new=batch, unassigned=q - batch, q_sc=replicate(before['q_sc']) + change + 2.,
               q_mica=replicate(before['q_mica']) - 2., q_salt=replicate(before['q_salt']))

    def allocate(x, v):
        if x is parent and v is V[j - 1]:
            return before
        if x is child and v is V[j]:
            return now
        raise AssertionError('Only the matched parent and target layers may be used')

    return SimpleNamespace(m=SimpleNamespace(loss=.75, e=.25, late=.25), allocation=allocate), X, V, now


class DispatchJointFlowTests(TestCase):
    def test_target_flows_and_route_changes_keep_parent_address_and_sign(self):
        t, X, V, _ = fixture(2, .09375)
        x = flow.extract(t, X, V, 2)
        self.assertEqual(set(x), {'q', 'q_growth', 'batch', 'unassigned', 'due', 'picked', 'flex', 'loss',
                                  'stock', 'free_end', 'dq_spod', 'dq_mica', 'dq_brine', 'c', 'c_prev',
                                  'c_prev2', 'planned_prev'})
        self.assertTrue(all(v.shape == (64,) for v in x.values()))
        np.testing.assert_allclose(x['q_growth'][:9],
                                   [4/20, -4/20, 2/20, -2/20, 1/20, -1/20, .5/20, -.5/20, 4/24])
        np.testing.assert_allclose(x['dq_spod'][:2], [6/20, -2/20])
        np.testing.assert_allclose(x['dq_mica'][:9], [-2/20] * 8 + [-2/24])
        np.testing.assert_allclose(x['dq_brine'], 0.)
        np.testing.assert_allclose(x['q_growth'], x['q'] - 1.)
        np.testing.assert_allclose(x['stock'], x['q'] - x['picked'] - x['flex'] - x['loss'])
        np.testing.assert_allclose(x['q'], x['batch'] + x['unassigned'])
        np.testing.assert_allclose(x['due'], .75 * x['c_prev'] + .25 * x['c_prev2'])
        np.testing.assert_allclose(x['planned_prev'][[0, 8]], [18/20, 22/24])

    def test_identity_contains_no_paid_lot_and_keeps_batch_definition(self):
        t, X, V, now = fixture(1, 0.)
        x = flow.extract(t, X, V, 1)
        np.testing.assert_allclose(x['picked'], x['due'])
        np.testing.assert_allclose(x['batch'], (.75 * now['due'] + now['earmarked'] + now['client']) / 20.)
        np.testing.assert_allclose(x['free_end'], now['inv'] / 20.)

    def test_rejects_broken_stock_pickup_and_route_accounts(self):
        for key in ('gate_out', 'held_old', 'batch_new', 'q_mica'):
            with self.subTest(key=key):
                t, X, V, now = fixture(1, .09375)
                now[key][0] += .01
                with self.assertRaisesRegex(AssertionError, 'warehouse accounting'):
                    flow.extract(t, X, V, 1)

    def test_rejects_stale_parent_commitment_or_unregistered_layer(self):
        t, X, V, _ = fixture(2, .09375)
        X[2][8, 5] += .01
        with self.assertRaisesRegex(AssertionError, 'warehouse accounting'):
            flow.extract(t, X, V, 2)
        with self.assertRaisesRegex(ValueError, 'Original #608 target layer'):
            flow.extract(t, X, V, 3)
