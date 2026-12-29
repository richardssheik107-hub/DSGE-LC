"""#818. Synthetic one-period deviations with two real settlement targets."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_v2_strip as src
from tests.test_lc_dispatch_financing_ledger import case


def sample(slope=2., j=1):
    (t, X, V, _, _), z, f = case()
    t.volume, t.unit, t.mode, t.extra, t.ix = .3, .4, 'near', False, 1
    t.lam, t.closure = 1., 'worker'
    t.m.c0 = SimpleNamespace(q=t.volume/src.live_interest.prior()['near']['median'], spot=2.)
    X[0][0, 3] = .1
    # Reuse the #728 consumption and settlement ledger on either dynamic layer.
    f['forward'] = 4.+slope*(f['spot']-2.)
    if j == 2:
        for levels in (X, V):
            for i in (3, 2):
                levels[i] = np.tile(levels[i-1], (8, 1))
        nxt = np.tile(t.m.successors(None, None), (8, 1, 1))
        t.m.successors = lambda state, now: nxt
        for a in (z, f):
            for k, y in a.items():
                a[k] = np.concatenate([y]*8)
        def allocation(x, v):
            if len(x) == 64:
                return z
            return f if len(x) == 1024 else {k: a[1::2] for k, a in f.items()}
        t.allocation = allocation
    return (t, X, V, j), z, f


class StripTests(unittest.TestCase):
    def test_both_target_layers_and_analytical_marginals(self):
        for j in (1, 2):
            a = src.extract(*sample(2., j)[0])
            self.assertEqual(tuple(a), src.FIELDS)
            self.assertTrue(all(v.shape == (8**j,) and v.dtype == float for v in a.values()))
            self.assertTrue(all(set(a[k]) <= {0., 1.} for k in src.FLAGS))
            assert_allclose(a['log_strip'], np.log(2.))
            assert_allclose(a['H'], 3.8)
            for i, v in zip(src.OWNERS, (1.5, 2.5, 1.9)):
                assert_allclose(a['mass_'+i], .9)
                assert_allclose(a['near_'+i], v)
                assert_allclose(a['far_'+i], 2.*v)
                assert_allclose(a['d1_'+i], v-1.9, atol=1.e-13)
                assert_allclose(a['d2_'+i], 2.*(v-1.9), atol=1.e-13)
                assert_allclose(a['kkt_'+i], abs(v-1.9), atol=1.e-13)
                assert_allclose(a['vertex_'+i], .3*abs(v-1.9), atol=1.e-13)
            for k in ('near_error', 'fold_error', 'vertex_error', 'out_F'):
                assert_allclose(a[k], 0., atol=1.e-13)
            for k in ('any_out', 'same_out', 'same_out_I', 'same_out_D'):
                assert_allclose(a[k], 1.)

    def test_opposite_side_only(self):
        a = src.extract(*sample(-2.)[0])
        assert_allclose(a['H'], 4.2)
        assert_allclose(a['any_out'], 1.)
        assert_allclose(a['same_out'], 0.)
        assert_allclose(a['same_I'], -1.2)
        assert_allclose(a['same_D'], -1.8)
        assert_allclose(a['out_I'], 1.)
        assert_allclose(a['out_D'], 1.)

    def test_zero_and_tiny_per_unit_gains(self):
        for slope, counts in ((0., (0.,0.)), (1., (0.,0.)), (1.+2.e-8, (0.,1.))):
            a = src.extract(*sample(slope)[0])
            for i, expected in zip(('I','D'), counts):
                assert_allclose(a['out_'+i], expected)
                assert_allclose(a['same_out_'+i], expected)
            if slope > 1.:
                self.assertTrue((a['vertex_D'] < src.TOL).all())
                self.assertTrue((a['kkt_D'] > src.TOL).all())

    def test_credit_multiplier_does_not_replace_downstream_mass(self):
        args, z, _ = sample()
        z['next_bonds'][:, 2] = -1.
        z['next_bonds'][:, 0] += 1.
        z['consumption'][:, 2] *= .8
        args[1][2][:, 11:14] = np.repeat(z['next_bonds'][:, :3], 8, axis=0)
        args[0].m.successors(None, None)[:, :, 11:14] = z['next_bonds'][:, None, :3]
        a = src.extract(*args)
        assert_allclose(a['mass_D'], .72)
        assert_allclose(a['far_D'], 5.)

    def test_no_averaging_across_origins(self):
        args, _, f = sample(0.)
        f['forward'][:16] *= 2.
        a = src.extract(*args)
        assert_allclose(a['H'], [8.]+[4.]*7)
        assert_allclose(a['any_out'], 0.)

    def test_reject_nonmatching_children_and_negative_prices(self):
        args, _, f = sample()
        f['forward'][0] += .1
        with self.assertRaises(ValueError):
            src.extract(*args)
        args, _, f = sample()
        f['forward'][:2] = 0.
        with self.assertRaises(ValueError):
            src.extract(*args)
        args, _, _ = sample()
        args[1][0][0, 3] *= -1
        with self.assertRaises(ValueError):
            src.extract(*args)

    def test_original_position_credit_and_limit_remain_required(self):
        args, z, _ = sample()
        z['h'][0, 0] += .01
        with self.assertRaises(ValueError):
            src.extract(*args)
        args, z, _ = sample()
        z['bond_price'][0] *= .5
        with self.assertRaisesRegex(ValueError, 'E35'):
            src.extract(*args)
        args, _, _ = sample()
        args[0].volume *= 1.1
        with self.assertRaises(ValueError):
            src.extract(*args)

    def test_strict_collateral(self):
        args, z, f = sample()
        # Preserve zero aggregate bonds and F's child budgets, with no collateral slack.
        z['next_bonds'][:, 3] = 0.
        z['next_bonds'][:, 0] += 6.
        args[1][2][:, 11:14] = np.repeat(z['next_bonds'][:, :3], 8, axis=0)
        args[0].m.successors(None, None)[:, :, 11:14] = z['next_bonds'][:, None, :3]
        f['next_bonds'][:, 3] -= 6./f['bond_price']
        f['next_bonds'][:, 0] += 6./f['bond_price']
        with self.assertRaisesRegex(ValueError, 'E21'):
            src.extract(*args)


if __name__ == '__main__':
    unittest.main()
