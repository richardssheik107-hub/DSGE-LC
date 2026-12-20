"""Public checks of the E24 components. No R7 weights or local paths required."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import operating_carry as carry


class OperatingCarryTests(unittest.TestCase):
    def test_positive_part_excludes_prepared_units_and_uses_surviving_stock(self):
        m = SimpleNamespace(p=SimpleNamespace(inventory_survival=.8), e=.25, late=.5, share=.5, u=3.)
        x = np.zeros((3, 20))
        x[:, 18], x[:, 5] = .25, .6
        q = np.array([.2, .5, 1.5])
        # Gross advance lots are .25, surviving free stock .20 and end stock .05.
        z = dict(q=q, c=np.ones(3), inv=np.full(3, .05), delivered=q+.15, client=np.full(3, .1),
                 earmarked=np.full(3, .15), hurry=np.array([0., 0., .5]), U=np.array([0., 0., 1.5]))
        u, pre, error = carry.service(m, x, z)
        np.testing.assert_allclose(pre, [-.15, 0., .5], atol=1e-15)
        np.testing.assert_allclose(u, z['U'], atol=1e-15)
        self.assertLess(max(error), 1e-14)
        z['U'][0] = .1
        self.assertEqual(carry.service(m, x, z)[2][0], .1)

    def test_covariances_have_opposite_sides_and_no_sample_correction(self):
        p = SimpleNamespace(inventory_survival=.8, storage_linear=.1, storage_quadratic=.6)
        M = np.repeat([[.6, 1.]], 8, axis=1)
        spot = np.repeat([[8., 12.]], 8, axis=1)
        service = np.repeat([[4., 2.]], 8, axis=1)
        now = [np.array([x]) for x in (11., .5, 2.)]
        v = carry.terms(p, .25, *now, M, spot, service)
        # E[MP'] = 8.4, E[MU'] = 2.2. Use gross losses before discount.
        expected = dict(mean_m=.8, mean_spot=10., mean_U=3., cov_spot=.4, cov_U=-.2,
                        price_decline=1., loss=2., discount=1.6, price_risk=-.32,
                        marginal_linear=.1, marginal_quadratic=.3, spending_linear=.05,
                        spending_quadratic=.075, current_service=.5, next_service_mean=1.44,
                        service_risk=-.12, next_service=1.32, carrying_cost=11.4-.8*8.4,
                        service_value=.5+.8*.75*2.2)
        for k, want in expected.items():
            self.assertAlmostEqual(v[k][0], want, msg=k)
        self.assertLess(v['identity'][0], 1e-14)
        with self.assertRaises(ValueError):
            carry.terms(p, .25, *now, M[:, :-1], spot[:, :-1], service[:, :-1])

    def test_stationary_interior_and_producer_discount(self):
        # Constant controls produce the stationary E24 identity at the center.
        rule = carry.bal.seven.rev.rule
        m = rule.Revised(rule.CASE)
        x = m.center[None, :]
        visits = []
        def f(points):
            visits.append(len(points))
            y = np.tile(m.positive_anchor, (len(points), 1))
            z = m.recover(points, y, np.zeros((len(points), 3)))
            z['settlement_error'] = np.zeros(len(points))
            return z
        z, _, _, v, M, _, _ = carry.evaluate(m, f, x)
        self.assertEqual(visits, [1, 16])
        self.assertGreater(v['stock_floor'][0], 0.)
        self.assertAlmostEqual(v['service_value'][0], z['U'][0]*(
            m.share+(1-m.share)*m.p.inventory_survival*m.p.beta))
        self.assertLess(abs(v['residual'][0]), 1e-10)
        np.testing.assert_allclose(M, m.p.beta)
        def shifted(points):
            out = f(points)
            if len(points) == 16:
                out['consumption'][:, 1] *= np.linspace(.95, 1.05, 16)
                out['consumption'][:, 2] *= 1.3
            return out
        M = carry.evaluate(m, shifted, x)[4]
        np.testing.assert_allclose(M[0], m.p.beta*np.linspace(.95, 1.05, 16)**(-m.p.gamma[1]))

    def test_no_acceptance_without_interior_or_history_match(self):
        valid = dict(source_ok=True, stock_floor=.01, urgent_floor=.02, settlement=1e-12,
                     residual=-1e-8, bond=1e-8, identity=1e-14, U_error=0., raw_gap=0.,
                     bridge=1e-15, storage_gap=0., archived_gap=0.)
        self.assertTrue(carry.accepted(valid))
        for k, value in [('source_ok', False), ('stock_floor', 0.), ('urgent_floor', 0.),
                         ('residual', -1.1e-8), ('bond', -2e-8), ('settlement', 1.01e-12),
                         ('U_error', 1.1e-11), ('archived_gap', 1.1e-11), ('bridge', 1e-9)]:
            self.assertFalse(carry.accepted(dict(valid, **{k: value})), msg=k)

    def test_recount_rejects_omitted_service_risk_and_false_coverage(self):
        p = SimpleNamespace(inventory_survival=.8, storage_linear=.1, storage_quadratic=.6)
        M, P, U = [np.repeat([pair], 8, axis=1) for pair in ([.6, 1.], [8., 12.], [4., 2.])]
        # At P=8.14, the cost side is 8.14+.4-.8*8.4 = 1.82, exactly the service side.
        now = [np.array([x]) for x in (8.14, .5, 2.)]
        vals = {k: float(v[0]) for k, v in carry.terms(p, .25, *now, M, P, U).items()}
        row = dict(vals, source_ok=True, stock_floor=.01, urgent_floor=.01, U_error=0.,
                   settlement=0., raw_gap=0., bridge=0., storage_gap=0., archived_gap=0., bond=0.)
        row['accepted'] = carry.accepted(row)
        self.assertTrue(row['accepted'])
        params = dict(survival=.8, share=.25, linear=.1, quadratic=.6)
        cases = {name: dict(params=params, **carry.summary([row]*896)) for name in carry.PLAN['models']}
        v = dict(sha256_lf=carry.fingerprints(carry.FILES), plan=carry.PLAN, cases=cases)
        carry.validate(v)
        cases['O114']['branches'] -= 16
        with self.assertRaisesRegex(ValueError, 'Coverage'):
            carry.validate(v)
        cases['O114']['branches'] += 16
        cases['R116']['moments']['service_risk'] = dict(mean=0., high=0., low=0.)
        with self.assertRaisesRegex(ValueError, 'Carry decomposition'):
            carry.validate(v)


if __name__ == '__main__':
    unittest.main()
