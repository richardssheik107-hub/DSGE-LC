"""Synthetic comparison of matched two-month flows, including delayed target dates."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_defer_compare as compare


def successors(x, z):
    y = np.zeros((len(x), 16, 27))
    y[:, :, 0] = np.repeat(np.arange(8), 2)
    y[:, :, 3] = np.tile([-1., 1.], 8)
    for i, key in ((4, 'q'), (5, 'c'), (17, 'planned'), (18, 'inv'), (19, 'due_next')):
        y[:, :, i] = z[key][:, None]
    return y


def allocate(x, v):
    move = v[:, 32]*2. if v.shape[1] == 33 else np.zeros(len(v))
    carried = x[:, 27] if x.shape[1] == 28 else np.zeros(len(v))
    c, ds, inv, price, basis = v[:, :5].T
    spot = np.exp(price)
    due, nxt = x[:, 19], .75*c+.25*x[:, 5]
    held, old = .09375*x[:, 5], .375*(due-.75*x[:, 5])
    picked = due-held+.9*old+carried-move
    reserve = .25*nxt/.9
    batch = .75*due+reserve+carried-move
    free = inv+ds-.9*x[:, 18]
    q = batch+free
    return dict(q=q, q_sc=.3*q, q_mica=.2*q, q_salt=.5*q, own=q-.5*batch, toll=.5*batch,
                batch_new=batch, unassigned=free, due=due, due_next=nxt, picked=picked,
                ds=ds, gate_out=ds+picked, client=.5*reserve, earmarked=.5*reserve, inv=inv,
                held=held, held_old=old, plant_stock=inv+reserve+held, c=c, planned=1.1*c,
                defer=move, backlog=carried, spot=spot, forward=spot*np.exp(basis), flex_price=spot)


def sample(j, change=True):
    m = SimpleNamespace(tau=.5, late=.25, e=.25, pickup_r=.09375, loss=.9, qref=2.,
                        title_excluded=0., c0=SimpleNamespace(flexible=1.), successors=successors)
    t = SimpleNamespace(m=m, prob=np.full(8, .125), allocation=allocate)
    x0 = np.zeros((1, 27))
    x0[0, [4, 5, 17, 18, 19]] = [10., 4., 4.4, 2., 4.]
    x, v = [x0], []
    for i in range(5):
        u = np.zeros((8**i, 32))
        u[:, :5] = [4., 2., 2., .2, .04]
        u[:, 1] += np.arange(len(u))%8*.2
        v.append(u)
        if i < 4:
            x.append(successors(x[i], allocate(x[i], u))[:, 1::2].reshape(-1, 27))
    problem = SimpleNamespace(inner=t, m=m, start=x[j].copy(), allocation=allocate)
    X, V = [x[j].copy()], [a.copy() for a in v[j:]]
    V[0] = np.column_stack((V[0], np.zeros(8**j)))
    if change:
        V[0][:, :5] += [.4, .3, .2, -.05, .1]
        V[0][:, 32] = .375
        V[1][:, 1] += np.arange(len(V[1]))%8*.1
        V[1][:, 3] += np.arange(len(V[1]))%8*.02
    for i, u in enumerate(V[:-1]):
        z = allocate(X[i], u)
        y = successors(X[i], z)[:, 1::2].reshape(-1, 27)
        X.append(np.column_stack((y, np.repeat(z['defer'], 8))) if i == 0 else y)
    return problem, x, v, j, X, V


class Compare(unittest.TestCase):
    def test_market_path_and_level_changes_use_identical_old_parent(self):
        for j in (1, 2):
            p, x, v, _, X, V = sample(j)
            before, after, table = compare.paths(p, x, v, j, X, V)
            baseline, flow = compare.market.path(p.inner, x, v, j)
            np.testing.assert_array_equal(before, baseline[0])
            np.testing.assert_array_equal(table['original_stock_change'], flow['physical'])
            self.assertEqual(tuple(table), (*compare.KEYS, 'original_stock_change'))
            self.assertEqual(before.shape, (8**j, 4))
            self.assertTrue(all(a.shape == (8**j,) for a in table.values()))
            scale = x[j][:, 4]
            expected = {'free': .2, 'stock': .2+.25*.75*.4/.9, 'defer': .75,
                        'next_backlog': .75, 'flex': .3, 'picked': -.75, 'gate': -.45,
                        'next_picked': .75+(.75-.09375)*.4, 'next_flex': .35, 'c': .4,
                        'planned': .44, 'next_held': .09375*.4, 'next_loss': .1*(.2+.075/.9)}
            for k, val in expected.items():
                np.testing.assert_allclose(table[k], val/scale, rtol=0., atol=1.e-14)
            np.testing.assert_allclose(after[:, 0]-before[:, 0], -.05)
            np.testing.assert_allclose(after[:, 3], .14)
            np.testing.assert_allclose(table['next_logspot'], .07)
            np.testing.assert_allclose(table['logbasis'], .1)
            np.testing.assert_allclose(table['next_gate'],
                                       table['next_q']+.9*table['stock']-table['next_stock'])
            if j == 2:
                self.assertGreater(np.ptp(table['defer']), 0.)

    def test_zero_move_nests_both(self):
        before, after, table = compare.paths(*sample(2, False))
        np.testing.assert_array_equal(before, after)
        for k in compare.KEYS:
            np.testing.assert_array_equal(table[k], np.zeros(64))

    def test_rejects_spliced_root_or_swapped_successors(self):
        for layer in (0, 1):
            args = sample(1)
            X = args[4]
            X[layer][[0, 1]] = X[layer][[1, 0]]
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                compare.paths(*args)

    def test_each_branch_before_averaging(self):
        for field in ('q_sc', 'backlog', 'defer', 'plant_stock', 'picked', 'toll', 'client'):
            def corrupt(x, v):
                z = allocate(x, v)
                if x.shape[1] == 28:
                    z[field][:2] += [.01, -.01]
                return z
            args = sample(1)
            args[0].allocation = corrupt
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare.paths(*args)


if __name__ == '__main__':
    unittest.main()
