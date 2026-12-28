from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_utilization_opt as utilization


def example():
    def row(values):
        return np.broadcast_to(values, (1, 3)).astype(float).copy()

    return {k: row(v) for k, v in dict(
        q=.25, target=[.25, 1.5, .25], toll=.125, a=1., prev_a=1., K=4.,
        own_share=.5, ded=.5, weight=1., slope=1., toll_slope=1., u=1.,
        scale=1., eta=2., chi=[0., 0., 1.], future0=.25, future1=[0., 0., 10.],
        lambda_own=0., lambda_toll=0., r0=1., mu=1., b=1.
    ).items()}


class UtilizationOptTests(TestCase):
    def test_analytic_interior_and_both_endpoints(self):
        result = utilization.solve(example())
        root = (4*(.25**2+.125**2))**(1/3)
        np.testing.assert_allclose(result['a_star'], [[root, 3., 4.]], rtol=0., atol=1.e-14)
        np.testing.assert_array_equal(result['lower'], [[.5, 3., .5]])
        self.assertGreater(result['derivative'][0, 1], 0.)
        self.assertLess(result['derivative'][0, 2], 0.)
        self.assertLess(np.max(result['kkt']), 1.e-14)

    def test_singleton_and_infeasible_line(self):
        y = example()
        y['target'][0] = [2., 2.125, 0.]
        y['toll'][0, 2] = 0.
        y['chi'][0, 2] = 0.
        result = utilization.solve(y)
        np.testing.assert_array_equal(result['feasible'], [[True, False, True]])
        np.testing.assert_array_equal(result['a_star'], [[4., np.nan, 0.]])
        np.testing.assert_array_equal(result['kkt'], [[0., np.nan, 0.]])

    def test_reproduce_original_binding_own_slot_with_dual(self):
        y = example()
        q = np.full((1, 3), .5)
        y.update(q=q, target=q, chi=np.zeros((1, 3)), scale=np.full((1, 3), 2.))
        # At a=1 the active own constraint has shadow value 2*F'(1).
        y['lambda_own'][:] = 2*(.5-(.5**2+.125**2))
        y['entry'] = np.zeros((1, 3))
        result = utilization.solve(y)
        np.testing.assert_array_equal(result['a_star'], y['a'])
        np.testing.assert_allclose(result['old_derivative'], .5-.5**2-.125**2, rtol=0., atol=1e-15)
        np.testing.assert_array_equal(result['old_residual'], 0.)

    def test_direct_old_bill_derivative_and_original_entry(self):
        y = example()
        y['b'][:] = .72
        y['r0'][:] = 1.02
        y['mu'][:] = .91
        y['toll_slope'] = y['mu']*y['b']/y['r0']
        y['own_share'][:] = .41
        y['ded'][:] = .36
        y['weight'][:] = .77
        y['chi'][:] = [.4, .7, 1.1]
        y['future1'][:] = [.21, .33, .27]
        y['lambda_own'][:] = [.12, .03, 0.]
        y['lambda_toll'][:] = [.02, .09, .11]

        def explicit_cost(a):
            mu, b, r0 = y['mu'], y['b'], y['r0']
            given = np.zeros_like(a)
            for route, share, slope in [('q', 'own_share', 'slope'), ('toll', 'ded', 'toll_slope')]:
                cap = a*y[share]
                gap = y[route]/cap-r0
                given += cap*(mu*r0/(1+b)+mu*gap+y[slope]*gap**2/2)
            adjust = (a-y['prev_a'])**2/y['K']+y['future0']*a**2-2*y['future1']*a
            return given + y['weight']*(y['scale']*y['K']/y['eta']*(a/y['K'])**y['eta']
                                        + y['chi']*adjust/2)

        eps = 1e-5
        expected = (explicit_cost(y['a']+eps)-explicit_cost(y['a']-eps))/(2*eps)
        result = utilization.solve(y)
        np.testing.assert_allclose(result['old_derivative'], expected, rtol=0., atol=5e-11)
        dual = (y['own_share']*y['lambda_own']+y['ded']*y['lambda_toll'])*y['u']
        future_adjustment = y['chi']*(y['a']*y['future0']-y['future1'])
        np.testing.assert_allclose(result['old_entry'], (expected-dual)/y['weight']-future_adjustment,
                                   rtol=0., atol=8e-11)

    def test_original_receipt_check_and_bad_parameters(self):
        y = example()
        with self.assertRaisesRegex(ValueError, 'Recorded original'):
            utilization.solve(dict(y, entry=np.ones((1, 3))))
        with self.assertRaisesRegex(ValueError, 'toll curvature'):
            utilization.solve(dict(y, toll_slope=2*y['toll_slope']))
        with self.assertRaisesRegex(ValueError, 'original line allocation'):
            utilization.solve(dict(y, q=10*y['q']))
        with self.assertRaisesRegex(ValueError, 'line values'):
            utilization.solve(dict(y, future0=np.ones((3,))))
