"""#735. No archive or local parameter fitting needed."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_local_observables as src, dispatch_model, live_limits
from tests.test_lc_dispatch_defer_problem import factory, original_four


class LocalObservablesTests(unittest.TestCase):
    def test_two_target_layers_and_real_trials_use_parent_plan(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            for j in (1, 2):
                now = t.allocation(x[j], v[j])
                prev = t.allocation(x[j-1], v[j-1])
                expected = []
                for i in range(8**j):
                    k = i//8
                    ratios = [now[key][i]/prev[key][k] for key in ('spot', 'q', 'plant_stock')]
                    expected.append(np.log([*ratios, now['forward'][i]/now['spot'][i],
                                            prev['planned'][k]/prev['q'][k]]))
                observed = src.observables(t, x, v, j)
                assert_allclose(observed, expected, atol=1.e-15, rtol=0.)
                # Off-solution changes in inherited plan must not replace
                # the plan from the perturbed parent control.
                x[j][:, 17] += 1.e-5
                assert_array_equal(src.observables(t, x, v, j)[:, 4], observed[:, 4])
                alternatives = []
                for step in (-1.e-6, 1.e-6):
                    trial = [u.copy() for u in v]
                    trial[j-1][:, 0] += step
                    alternatives.append(src.observables(t, x, trial, j))
                tangent = (alternatives[1]-alternatives[0])/2.e-6
                assert_allclose(tangent[:, [1, 4]], -1., atol=1.e-9, rtol=0.)
                assert_allclose(tangent[:, 3], 0., atol=1.e-14)

    def test_adverse_units_and_transaction_face_ties(self):
        bids = np.array([[0., 0., 0.], [1., 0., -1.], [-3., 3., 0.], [-4., .5, .5],
                         [2.e10, -1.e10, -1.e10], [5., -3., 0.], [-3., 0., 1.]])
        actual = src._box(bids, 1.)
        assert_array_equal(actual, [[0,0,0], [0,0,0], [-1,1,0], [-1,0,0],
                                    [1,0,0], [1,-1,0], [-1,0,0]])
        z, _ = live_limits.project(bids, 1.)
        assert_array_equal(z[actual != 0], actual[actual != 0])

    def test_real_solver_faces_dynamic_and_leaf(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            actual = src.faces(t, x, v)
            for name, values in actual.items():
                self.assertEqual(values.shape, (4096 if name.startswith('leaf_') else 585,))
                self.assertEqual(values.dtype, np.int8)
                self.assertTrue(np.isin(values, (-1, 0, 1) if name.startswith('H_') else (0, 1)).all())
            self.assertNotIn('leaf_H_D', actual)
            z = t.allocation(x[0], v[0])
            f = t.allocation(x[1], v[1])
            h = z['h']+(src.live_quota.values(t.m,z,f)-z['forward'][:, None])/t.unit
            projected, _ = live_limits.project(h, t.volume)
            for i, key in enumerate(('H_I', 'H_D', 'H_F')):
                if actual[key][0]:
                    self.assertAlmostEqual(actual[key][0]*t.volume, projected[0, i])
            assert_array_equal(actual['flex'][:1], z['ds'] > t.m.c0.flexible)
            with self.assertRaises(ValueError):
                src.faces(t, x[:-1], v[:-1])

    def test_face_choice_is_dimensionless(self):
        # With very different quantity and price units, raw comparisons
        # select the opposite face. Euler terms returned here are scaled.
        m = SimpleNamespace(p=SimpleNamespace(debt_floors=(0., 0., 0.), gamma=(1.,)*4),
                            c0=SimpleNamespace(output=100., q=1., spot=100., flexible=2.),
                            other=np.ones(3), ded=1., mix=np.ones(3), qref=100., nu=26)
        t = SimpleNamespace(m=m, prob=np.full(8, .125), volume=.2, unit=1.e-10)
        def equations(x, z, f, scaled, prob):
            self.assertTrue(scaled)
            a = np.zeros((len(x), 26))
            a[:, 8] = a[:, 19] = .05
            return a
        m.conditions = equations
        z = dict(next_bonds=np.full((1, 4), 2.), bond_price=np.ones(1), collateral=np.ones(1),
                 spot=np.ones(1), h=np.zeros((1, 3)), space=np.full((1, 6), .05),
                 mult=np.ones((1, 6)), ds=np.array([2.]), hurry=np.zeros(1),
                 inv=np.array([2.]), forward=np.ones(1))
        f = dict(spot=np.ones(8), consumption=np.ones((8, 4)))
        flags = src._layer(t, np.zeros((1, 27)), np.zeros((1, 32)), z, f)
        self.assertTrue(flags['stock'][0] and flags['debt_D'][0])
        self.assertFalse(flags['flex'][0])
        self.assertFalse(any(flags[k][0] for k in src.CELLS))


if __name__ == '__main__':
    unittest.main()
