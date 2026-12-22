"""Small analytic checks for the joint moment and route restrictions, without data files."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_moments as dm, route_dimension as rd


class DispatchBounds(unittest.TestCase):
    def test_centered_moments_against_explicit_covariances(self):
        rng = np.random.default_rng(822)
        data = rng.normal(size=(13, 3)) * [1., 15., 2.]
        impulse = rng.normal(size=(13, 9, 3, 3))
        mix = rng.normal(size=(3, 3))
        target, terms, sd = dm.matrices(data, impulse)
        observed = np.corrcoef(data.T)
        # Sum across independent dates and independent columns of the shock factor.
        model = sum(np.cov(((h @ column) / sd).T)
                    for h in impulse.swapaxes(0, 1) for column in mix.T)
        ij = ([0, 1, 0, 2, 2, 0], [0, 1, 1, 2, 1, 2])
        np.testing.assert_allclose(target, observed[ij], atol=1e-12)
        np.testing.assert_allclose(np.einsum('kij,ji->k', terms, mix @ mix.T),
                                   model[ij], atol=1e-12)
        units = np.array([2., .5, 7.])
        other = dm.matrices(data * units + 10., (impulse + 5.) * units[:, None])
        np.testing.assert_allclose(other[0], target, atol=1e-12)
        np.testing.assert_allclose(other[1], terms, atol=1e-12)

    def test_analytic_moment_gaps_and_dual(self):
        # Price and its lag are identical in the model. The target has zero
        # autocovariance and a feasible correlation of .6 with output at both dates.
        pp, qq = np.diag([1., 0., 0.]), np.diag([0., 1., 1.])
        pq = np.zeros((3, 3))
        pq[0, 1] = pq[1, 0] = .5
        target = np.array([1., 1., .6, 1., .6, 0.])
        for units in ([1., 1., 1.], [-3., .1, 7.]):
            terms = np.array([pp, qq, pq, pp, pq, pp]) * np.outer(units, units)
            # Independence kills PQ. General covariance matches P and Q.
            # Adding the lag forces the common PP moment halfway between 0 and 1.
            for n, diag, exact in [(3, True, .6), (3, False, 0.), (6, False, .5)]:
                with self.subTest(units=units, n=n, diagonal=diag):
                    t, b = target[:n], terms[:n]
                    result = dm.bracket(t, b, diagonal=diag)
                    self.assertLessEqual(result['lower'], exact + 1e-9)
                    self.assertGreaterEqual(result['upper'], exact - 1e-9)
                    self.assertLessEqual(result['upper'] - result['lower'], 2e-5)
                    y = np.array(result['certificate'])
                    self.assertLessEqual(abs(y).sum(), 1. + 1e-10)
                    self.assertAlmostEqual(max(0., -t @ y), result['lower'], places=10)
                    dual = np.einsum('k,kij->ij', y, b)
                    values = np.diag(dual) if diag else np.linalg.eigvalsh(dual)
                    self.assertGreaterEqual(min(values), -1e-9)

    def test_unobservable_shock_direction(self):
        b = np.zeros((3, 3, 3))
        b[0, 0, 0] = 1.
        b[1, 1:, 1:] = 1.
        with self.assertRaisesRegex(ValueError, 'Common null direction'):
            dm.bracket(np.array([1., 1., 0.]), b)


class RouteBounds(unittest.TestCase):
    def test_exact_one_factor_with_time_varying_scale(self):
        x = np.array([-.1, .2, .75, -.4])
        volumes = np.array([16., 100., 4., 12.])
        q = volumes[:, None] * np.exp(x[:, None] * [2., -1., .7] + [.3, -.2, .1])
        self.assertAlmostEqual(rd.factor(q, np.zeros(len(q), int)), 0., places=9)

    def test_minimum_width_and_relaxations(self):
        a = .8
        q = 100. * np.exp(a * np.eye(3))
        groups = np.zeros(3, int)
        # The optimal zero-sum unit L1 contrast is (-.5, .25, .25), up to
        # permutation and sign. The full log range is therefore .75 * a.
        exact = np.tanh(3. * a / 8.)
        for data in [q, q[:, [2, 0, 1]], q * np.array([31., 28., 30.])[:, None]]:
            self.assertAlmostEqual(rd.factor(data, groups), exact, places=9)
        rounded = rd.factor(q, groups, 5.)
        self.assertTrue(0. < rounded < exact)
        self.assertAlmostEqual(rd.factor(q, np.array([0, 0, 1])), 0., places=9)
        with self.assertRaisesRegex(ValueError, 'Volume'):
            rd.factor(q, groups, 100.)

    def test_toll_share_range_and_rounding(self):
        # Either orientation gives range .2 + .2*k for k >= 0.
        q = np.array([[40., 40., 20.], [20., 40., 40.]])
        self.assertAlmostEqual(rd.toll(q, 0.)['mica'], .2, places=9)
        self.assertAlmostEqual(rd.toll(q * 7., 0.)['mica'], .2, places=9)
        self.assertTrue(0. < rd.toll(q, 5.)['mica'] < .2)

    def test_toll_necessary_bound_on_feasible_mixtures(self):
        mica = np.array([.2, .5, .4, .3])
        own = np.column_stack([.6 * (1. - mica), mica, .4 * (1. - mica)])
        toll = np.array([.8, .15, .05])
        for w in [np.array([.1, .4, .24, .16]), np.full(4, .25)]:
            q = 1000. * (own * (1. - w[:, None]) + toll * w[:, None])
            bound = rd.toll(q, 0.)['mica']
            self.assertLessEqual(bound, np.ptp(w) + 1e-9)
            self.assertLessEqual(rd.toll(q, 5.)['mica'], bound + 1e-9)


if __name__ == '__main__':
    unittest.main()
