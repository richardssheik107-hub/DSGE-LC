from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_clock_path as clock


def allocation(x, v):
    spot, q, stock, forward = np.exp(v[:, :4]).T
    one = np.ones(len(x))
    zero = np.zeros(len(x))
    return dict(spot=spot, q=q, plant_stock=stock, forward=forward, held=zero, client=zero,
                c=one, j=one, next_bonds=np.zeros((len(x), 4)), h=np.zeros((len(x), 3)),
                planned=one, inv=one, a_sc=one, a_mica=one, a_salt=one,
                raw_buy=np.zeros((len(x), 2)), raw_use=np.zeros((len(x), 2)))


def example(ix, mode, arm, k):
    model_id, label, _ = clock.timed.timed.alt.CASES[ix]
    now, later, end = clock.timed.timed.alt.P['designs'][label]
    scale = np.array([.2 * now, .3, .4, .5])
    rho = np.array([.8, .75, .7, .8])
    m = SimpleNamespace(now=now, later=later, end=end, primitive=(.2, .3, .4, .5),
                        e=.25, late=.25, u=2., title_excluded=0.,
                        pickup_r=.09375 if arm == 'both' else 0., flex_k=2. if arm == 'both' else 0.,
                        eps=np.array(list(product((-1., 1.), repeat=4))), prob=np.full(16, 1./16),
                        center=np.zeros(27), ns=27)
    m.p = SimpleNamespace(shock_scales=scale, shock_persistence=rho, depreciation=.1,
                          shock_names=('z_omega', 'z_m', 'z_pj', 'z_kappa'))
    t = SimpleNamespace(m=m, ix=ix, id=model_id, mode=mode, extra=False, lam=1.,
                        prob=np.full(8, .125), policy=np.zeros((32, 27)), h=np.zeros(3),
                        center=np.zeros(27), allocation=allocation)
    m.successors = lambda parent, z: clock.timed.transition(t, parent, z)
    root = np.zeros((1, 27))
    root[0, :4] = m.eps[2*k + 1] * scale
    root[0, 23] = .1 * (rho[0] * now + later)
    root[0, 0] += root[0, 23]
    root[0, 1] += .12
    x, v = [root], [np.pad([[1., 2., 3., 1.1]], ((0, 0), (0, 28)))]
    changes = np.array([[-.07, -.05, .09, -.2], [.13, .15, -.11, .4]])
    for i in range(4):
        full = m.successors(x[i], allocation(x[i], v[i]))
        x.append(full[:, 1::2].reshape(-1, 27))
        # Other shocks and older histories affect outcomes but cancel only after averaging.
        demand = np.tile(np.repeat([0, 1], 4), 8**i)
        nuisance = np.tile([-.03, -.01, .01, .03], 2 * 8**i)
        history = .01 * (np.arange(8**i) - (8**i - 1) / 2)
        nuisance += np.repeat(history, 8)
        control = np.zeros((8**(i + 1), 32))
        control[:, :3] = np.repeat(v[i][:, :3], 8, axis=0) + changes[demand, :3] + nuisance[:, None]
        control[:, 3] = control[:, 0] + changes[demand, 3] + nuisance
        v.append(control)
    return t, x, v, changes


class DispatchClockPathTests(unittest.TestCase):
    def test_mean_log_endpoints_and_conditioning_in_both_clocks_and_modes(self):
        for ix, mode, arm, j in product((1, 3), ('near', 'free'), ('identity', 'both'), (1, 2)):
            with self.subTest(ix=ix, mode=mode, arm=arm, j=j):
                t, x, v, expected = example(ix, mode, arm, k=7)
                branch, levels = clock.extract(t, np.int64(7), j, x, v)
                self.assertEqual(branch.shape, (2, 4))
                self.assertEqual(levels.shape, (2, 2))
                np.testing.assert_allclose(branch, expected, atol=1.e-12, rtol=0.)
                np.testing.assert_allclose(levels, [[1.+.03*(j-1), 2.+.05*(j-1)],
                                                    [1.+.03*j, 2.+.05*j]], atol=1.e-12, rtol=0.)
                # Negative target news can coexist with a positive demand state.
                self.assertGreater(x[1][0, 0], 0.)

    def test_rejects_material_opening_sign_and_misordered_target(self):
        t, x, v, _ = example(1, 'near', 'both', k=7)
        with self.assertRaisesRegex(ValueError, 'Opening material sign'):
            clock.extract(t, 5, 2, x, v)
        x[2] = x[2].copy()
        x[2][[0, 1]] = x[2][[1, 0]]
        with self.assertRaisesRegex(AssertionError, 'Ordered stored high-collateral children'):
            clock.extract(t, 7, 2, x, v)

    def test_checks_unstored_collateral_twins_and_rejects_other_depths(self):
        t, x, v, _ = example(3, 'free', 'identity', k=0)
        move = t.m.successors

        def corrupt(parent, z):
            successors = move(parent, z)
            successors[:, 0, 3] += .01
            return successors

        t.m.successors = corrupt
        with self.assertRaisesRegex(AssertionError, 'Original four-innovation state transition'):
            clock.extract(t, 0, 1, x, v)
        with self.assertRaisesRegex(ValueError, 'Four transitions'):
            clock.extract(t, 0, 1, x[:-1], v[:-1])
