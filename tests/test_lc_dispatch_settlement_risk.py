"""#710 synthetic valuation and signed futures face checks."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_settlement_risk as src


def case():
    p = SimpleNamespace(beta=.9, gamma=(1., 1., 1., 1.))
    m = SimpleNamespace(p=p, c0=SimpleNamespace(q=.8, spot=2.), pickup_r=.09375,
                        flex_k=.6, u=.6, title_excluded=0., prob=np.full(16, 1./16))
    t = SimpleNamespace(m=m, ix=1, mode='near', extra=False, prob=np.full(8, .125),
                        volume=.2, unit=.4)
    # Each current parent has eight low and eight high future spots.
    z = dict(forward=np.array([2., 14./3., 5.]), consumption=np.ones((3, 4)),
             h=np.array([[.2, -.2, 0.], [0., .2, -.2], [-.2, .2, 0.]]))
    z['consumption'][1, 1] = 2.
    low = [[1., 2., 1., 1.], [1., 2., 4., 1.], [1., 2., 1., 1.]]
    high = [[1., 1., 2., 1.], [1., 1., 1., 1.], [1., 1., 2., 1.]]
    f = dict(spot=np.repeat([1., 3., 2., 6., 5., 5.], 8),
             consumption=np.repeat(np.stack([low, high], axis=1).reshape(6, 4), 8, axis=0))
    return t, z, f


class RiskTests(unittest.TestCase):
    def test_conditional_covariance_and_three_valuation_gaps(self):
        t, z, f = case()
        r = src.risk(t, z, f)
        self.assertEqual(tuple(r), src.FIELDS)
        self.assertTrue(all(a.shape == (3,) for a in r.values()))
        assert_allclose(r['expected'], [2., 4., 5.])
        assert_allclose(r['gap'], [0., -2./3., 0.])
        assert_allclose(r['value_I'], [7./3., 14./3., 5.])
        assert_allclose(r['value_D'], [5./3., 26./5., 5.])
        assert_allclose(r['value_F'], [2., 4., 5.])
        assert_allclose(r['mass_I'], [.675, 1.35, .675])
        assert_allclose(r['cov_I'], [.225, .9, 0.])
        assert_allclose(r['risk_I'], [-1./3., -2./3., 0.])
        assert_allclose(r['limit_I'], [1./3., 0., 0.], atol=1.e-14)
        assert_allclose(r['limit_F'], [0., -2./3., 0.], atol=1.e-14)
        for k, owner in enumerate(src.OWNERS):
            assert_allclose(r['risk_'+owner]+r['limit_'+owner], r['gap'], atol=1.e-14)
            assert_array_equal(r['side_'+owner], np.sign(z['h'][:, k]))
            assert_array_equal(r['bound_'+owner], z['h'][:, k] != 0.)
        # A zero price gap does not imply that the submitted position is interior.
        self.assertEqual(r['bound_D'][2], 1)
        self.assertEqual(r['limit_D'][2], 0.)

    def test_current_consumption_affects_mass_but_not_valuation(self):
        t, z, f = case()
        before = src.risk(t, z, f)
        z['consumption'][:, 1:] *= 3.
        after = src.risk(t, z, f)
        for name in src.FIELDS:
            factor = 3. if name.startswith(('mass_', 'cov_')) else 1.
            assert_allclose(after[name], factor*before[name], atol=1.e-14)

    def test_binding_labels_do_not_replace_kkt(self):
        t, z, f = case()
        wrong = z['h'].copy()
        wrong[0] *= -1.
        for bad in (dict(z, h=wrong), dict(z, h=z['h']+.01), dict(z, forward=z['forward']+.05)):
            with self.assertRaisesRegex(ValueError, 'position'):
                src.risk(t, bad, f)

    def test_incomplete_or_inconsistent_signs_rejected(self):
        t, z, f = case()
        with self.assertRaisesRegex(ValueError, 'arrays'):
            src.risk(t, z, dict(f, spot=f['spot'][1::2]))
        f['consumption'][1, 1] *= 1.1
        with self.assertRaisesRegex(ValueError, 'twins'):
            src.risk(t, z, f)
        f['consumption'][1, 1] = 0.
        with self.assertRaisesRegex(ValueError, 'Positive'):
            src.risk(t, z, f)


if __name__ == '__main__':
    unittest.main()
