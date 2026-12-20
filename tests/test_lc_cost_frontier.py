"""Small public Gram pencils for the common cost-calendar separating plane."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import cost_frontier as cf


def tradeoff():
    # Each design can match one coordinate separately. All mixtures satisfy pp+kk=2.
    g = np.zeros((2, 6, 3, 3))
    g[:, 5] = np.eye(3)
    g[0, 0] = g[1, 1] = 2*np.eye(3)
    b = np.array([[1.3, 1.5], [1.3, 1.5], [-1., 1.], [-1., 1.], [-1., 1.]])
    return g, b


class FrontierPencils(unittest.TestCase):
    def test_center_dates_and_integrate_correlated_contemporaneous_shocks(self):
        rng = np.random.default_rng(279)
        # Outcome, observation month, news month, innovation. The same loading
        # applies independently at each news month; flattening news first is wrong.
        x = rng.normal(size=(8, 7, 5, 3))
        x += 10*rng.normal(size=(8, 1, 5, 3))
        B = np.array([[1., .3], [-.8, .4], [0., 2.]])
        g = cf.forms(x)
        np.testing.assert_allclose(g, g.swapaxes(-2, -1))
        p, lag, q, k = x[:4]@B
        def inner(a, b):
            # Center the observation dimension for each news date and factor.
            return sum((a[:, t, j]-a[:, t, j].mean()) @ (b[:, t, j]-b[:, t, j].mean())
                       for t in range(5) for j in range(2))
        expected = [inner(p, p), inner(k, k), inner(p, lag), inner(p, q), inner(lag, q), inner(q, q)]
        np.testing.assert_allclose(np.trace(g@(B@B.T), axis1=1, axis2=2), expected, atol=1e-11)
        np.testing.assert_allclose(cf.forms(x+2.), g, atol=1e-11)

    def test_whitening_support_is_attained_and_bounds_mixtures(self):
        rng = np.random.default_rng(73)
        g = np.stack([cf.forms(rng.normal(size=(4, 7, 3, 3))) for _ in range(5)])
        w = cf.whiten(g)
        c = np.array([-.2, .1, .3, 0., -.4])
        b = np.array([[1., 2.], [.1, .2], [-.7, -.3], [-.1, .8], [.4, .45]])
        low, top = cf.certify(w, b, c)
        self.assertAlmostEqual(low, min(np.dot(c, corner) for corner in product(*b)))
        pooled = np.zeros(6)
        for i, gram in enumerate(g):
            # The last column of the maximizing eigensystem maps back with L^(-T).
            _, v = np.linalg.eigh(np.einsum('a,aij->ij', c, w[i]))
            direction = np.linalg.solve(np.linalg.cholesky(gram[-1]).T, v[:, -1])
            attained = direction @ gram @ direction
            self.assertAlmostEqual(attained[-1], 1.)
            self.assertAlmostEqual(c@attained[:-1], top[i])
            B = rng.normal(size=(3, 2))
            moments = np.trace(gram@(B@B.T), axis1=1, axis2=2)
            self.assertLessEqual(c@moments[:-1]/moments[-1], top[i]+1e-12)
            pooled += (i+1)*moments
        self.assertLessEqual(c@pooled[:-1]/pooled[-1], max(top)+1e-12)

    def test_singular_denominator_layout_and_nonfinite_inputs(self):
        g, _ = tradeoff()
        with self.assertRaisesRegex(ValueError, 'Gram layout'):
            cf.whiten(g[:, :-1])
        g[0, -1, 1, 1] = 0.
        with self.assertRaisesRegex(ValueError, 'Degenerate output'):
            cf.whiten(g)
        g[0, -1, 1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, 'Gram layout'):
            cf.whiten(g)


class CommonInequalityTests(unittest.TestCase):
    def test_joint_plane_can_separate_when_each_projection_overlaps(self):
        g, b = tradeoff()
        w = cf.whiten(g)
        for subset in (['pp'], ['kk'], cf.PLAN['sets']['no_capacity']):
            result, _ = cf.score(g, w, b, subset)
            self.assertLessEqual(abs(result['gap']), cf.PLAN['safety'])
            self.assertAlmostEqual(result['lp_upper'], 0.)
        for sign in (1., -1.):
            if sign < 0:
                b[:2] = [0., .7]
            r, per_design = cf.score(g, w, b, ['pp', 'kk'])
            np.testing.assert_allclose(r['weights'], [sign*.5, sign*.5, 0., 0., 0.], atol=1e-12)
            np.testing.assert_allclose(per_design, [sign, sign], atol=1e-12)
            self.assertAlmostEqual(r['gap'], .3)
            self.assertAlmostEqual(r['lp_upper'], .3)
            self.assertLess(r['crosscheck'], 1e-13)

    def test_off_diagonal_extremum_needs_an_extra_cut_and_raw_crosscheck(self):
        g, b = tradeoff()
        g = g[:1].copy()
        g[0, 0] = [[1., .5, 0.], [.5, 1., 0.], [0., 0., .3]]
        b[0] = (2., 2.5)
        w = cf.whiten(g)
        r, _ = cf.score(g, w, b, ['pp'])
        self.assertGreaterEqual(r['iterations'], 2)
        self.assertAlmostEqual(r['model_upper'], 1.5)
        self.assertAlmostEqual(r['gap'], .5)
        self.assertLessEqual(abs(r['lp_upper']-r['gap']), cf.PLAN['tolerance'])
        w[0, 0] += .1*np.eye(3)
        with self.assertRaisesRegex(ValueError, 'Generalized eigenvalues'):
            cf.score(g, w, b, ['pp'])

    def test_box_projects_signed_correlations_to_common_variance_denominator(self):
        t = dict(P=[1., 3.], now_Q=[-.4, -.2], lag=[1., 2.], lag_Q=[-.1, .3])
        limits = dict(price_variance=[1., 9.], capacity_limit=.2, cov=[.4, .6])
        with patch.object(cf.cr, 'targets', return_value=(t, limits)):
            np.testing.assert_allclose(cf.box(), [[1., 9.], [0., .04], [.4, .6],
                                                  [-1.2, -.2], [-.2, .6]])

    def test_archive_scope_and_lineage_precede_any_private_load(self):
        with patch.object(cf.cr, 'validate', return_value={'source': 'expected'}), \
                patch.object(cf.cr, 'archived') as archived, patch.object(cf, 'digest', return_value='A'), \
                patch.object(cf.np, 'load', side_effect=AssertionError('No private arrays')):
            archived.return_value = [], 'changed'
            with self.assertRaisesRegex(ValueError, 'Calendar archive'):
                cf.load(Path('.'))
            for item in (dict(minimum=1., pulse='B'), dict(minimum=0., pulse='A'), dict(error='failed')):
                archived.return_value = [[(item, Path('unused'), False)]], 'expected'
                with self.assertRaisesRegex(ValueError, 'Lineage'):
                    cf.load(Path('.'))
            archived.return_value = [], 'expected'
            with self.assertRaisesRegex(ValueError, 'Grid'):
                cf.load(Path('.'))

    def test_public_summary_and_projection_scope(self):
        v = cf.validate(cf.read(cf.OUT))
        self.assertEqual(v['plan']['count'], 3*1152)
        self.assertLessEqual(abs(v['fits']['no_capacity']['gap']), cf.PLAN['safety'])
        for key, r in v['fits'].items():
            if key != 'no_capacity':
                self.assertGreater(r['gap'], cf.PLAN['safety'])
            self.assertLessEqual(abs(r['lp_upper']-r['gap']), cf.PLAN['tolerance'])
            low = min(np.dot(r['weights'], z) for z in product(*v['targets']))
            self.assertAlmostEqual(r['gap'], low-r['model_upper'])
        for k, change in [('gap', -1.), ('market_floor', 1.), ('lp_upper', -1.),
                          ('argmax', 3456), ('iterations', 0), ('crosscheck', 1e-8),
                          ('weights', [0., 0., 0., 1., 0.]), ('weights', [1., 1., 0., 0., 0.])]:
            bad = deepcopy(v)
            bad['fits']['original'][k] = change
            with self.assertRaises(ValueError, msg=k):
                cf.validate(bad)
        bad = deepcopy(v)
        bad['targets'][0][0] += .001
        with self.assertRaisesRegex(ValueError, 'Target'):
            cf.validate(bad)


if __name__ == '__main__':
    unittest.main()
