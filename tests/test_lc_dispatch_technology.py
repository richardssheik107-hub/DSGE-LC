"""Local synthetic checks of common and dedicated production capacity."""
import unittest

import numpy as np

from scripts.lc_evidence import contract_pool as cp, contract_pool_audit as ca
from scripts.lc_evidence import route_dispatch as rd, dispatch_audit as da


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0, equal_nan=False)


def points(m):
    x = np.tile(m.center, (2, 1))
    x[:, 1] = [.02, -.025]
    x[:, 5] *= [.97, 1.02]
    x[:, 19] *= [1.01, .98]
    y = np.tile(m.positive_anchor, (2, 1))
    y[:, 0] *= [1.011, .986]
    y[:, 2] *= [.98, 1.017]
    y[:, 19] *= [.995, 1.008]
    return x, y, np.zeros((2, 3))


def levels(z, key):
    return np.column_stack([z[key + '_' + k] for k in rd.ROUTES])


class TestDispatchTechnology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {name: rd.Dispatch(rd.design(name)) for name in rd.CASES}
        cls.models['pool'] = cp.Separate(cp.CASE)

    def test_cell_cost_gradients_and_budgets(self):
        for name, m in self.models.items():
            with self.subTest(name=name):
                x, y, h = points(m)
                base = rd.sa.Adjustment.recover(m, x, y.copy(), h)
                z = m.recover(x, y.copy(), h)
                q, a, t = z['q'], z['active'], z['toll']
                dedicated = name == 'pool'
                fixed = np.zeros(3)
                if dedicated:
                    t0 = m.tau * m.c0.commitment * (1 - m.e + m.e / m.loss)
                    fixed = np.array(cp.TOLL) * (t0 / m.c0.q)
                    check(levels(z, 'toll'), t[:, None] * cp.TOLL)
                w = np.tile(rd.SHARES - fixed, (len(x), 1))
                route = 'mica' if dedicated else rd.CASES[name][0]
                if route != 'none':
                    w[:, rd.ROUTES.index(route)] *= np.exp(-x[:, 1])
                check(levels(z, 'feed'), rd.HEADROOM * a[:, None] * (w + fixed))
                # Derive resource use from each physical cell. Hold the observed
                # within-pool allocation fixed when differentiating the value.
                total = levels(z, 'q')
                check(total.sum(1), q)
                ordinary = total - levels(z, 'toll') if dedicated else total
                shares = ordinary / (q - t if dedicated else q)[:, None]
                check(shares, w / w.sum(1, keepdims=True))

                def expense(volume, active, toll):
                    def cost(flow, capacity):
                        return m.p.alpha_q * flow * (flow / capacity)**m.b / (1 + m.b)
                    main = volume - toll if dedicated else volume
                    cells = cost(main[:, None] * shares, active[:, None] * w)
                    if dedicated:
                        cells += cost(toll[:, None] * cp.TOLL, active[:, None] * fixed)
                    return cells.sum(1) - cost(volume, active)

                step = 1e-20
                cost = expense(q, a, t)
                mc = expense(q + 1j * step, a, t).imag / step
                entry = expense(q, a + 1j * step, t).imag / step
                fee = expense(q, a, t + 1j * step).imag / step
                check(z['dispatch_cost'], cost)
                check(z['dispatch_mc'], mc)
                check(z['delta_MC'] - base['delta_MC'], mc)
                check(z['activation'] - base['activation'], entry)
                for key in ('fee', 'charge'):
                    check(z[key] - base[key], fee)
                for key in ('cq', 'line_expense'):
                    check(z[key] - base[key], cost)
                if dedicated:
                    check(z['seg_fee'], fee)
                    self.assertLess(fee[0] * fee[1], 0)
                if name == 'split':
                    check(cost, 0.)
                paid = t * fee
                check((z['next_bonds'] - base['next_bonds']) * z['bond_price'][:, None],
                      np.column_stack((np.zeros(len(x)), paid - cost, -paid, cost)))
                check(z['next_bonds'].sum(1), 0.)
                check(z['raw_bond_sum'] - base['raw_bond_sum'], -cost / z['bond_price'])

    def test_jobs_inventory_and_all_successors(self):
        for name, m in self.models.items():
            with self.subTest(name=name):
                x, y, h = points(m)
                z = m.recover(x, y, h)
                due = (1 - m.late) * y[:, 2] + m.late * x[:, 5]
                early = m.e * due / m.loss
                batch = (1 - m.e) * x[:, 19] + early
                check(z['batch_new'], batch)
                check(z['toll'], m.tau * batch)
                check(z['committed_own'], (1 - m.tau) * batch)
                check(z['unassigned'], z['ds'] + z['inv'] - m.loss * x[:, 18])
                check(z['own'], z['committed_own'] + z['unassigned'])
                check(z['q'], z['own'] + z['toll'])
                check(z['client'], m.tau * early)
                check(z['earmarked'], (1 - m.tau) * early)
                check(z['physical'], z['inv'] + z['client'] + z['earmarked'])
                check(z['physical_delivery'], z['ds'] + x[:, 19])
                check(z['physical_delivery'] + z['physical'],
                      z['q'] + m.loss * x[:, 18] + m.e * x[:, 19])
                check(z['point_price'], z['spot'] + m.tau * z['charge'])
                check(z['advance_price'], z['point_price'] - m.share * z['U'] + m.charge_store)
                nxt = m.successors(x, z)
                for index, value in [(5, y[:, 2]), (17, z['planned']), (18, z['inv']),
                                     (19, due), (20, z['active'])]:
                    check(nxt[:, :, index] - value[:, None], 0.)

    def test_one_new_order_across_three_dates(self):
        for name, m in self.models.items():
            with self.subTest(name=name):
                x = np.tile(m.center, (2, 1))
                pulse = .001
                early, late = 1 - m.late, m.late
                for month, (now, following) in enumerate([(0., early), (early, late), (late, 0.)]):
                    u = np.tile(m.positive_anchor, (2, 1))
                    if month == 0:
                        u[1, 2] += pulse
                    z = m.recover(x, u, np.zeros((2, 3)))
                    check(np.diff(z['due']), pulse * now)
                    check(np.diff(z['earmarked'] + z['client']), pulse * following * m.e / m.loss)
                    check(np.diff(z['batch_new']), pulse * ((1 - m.e) * now + following * m.e / m.loss))
                    x = m.successors(x, z)[:, 0]

    def test_auditor_flags_corruption_and_unclipped_shortfall(self):
        for name, audit in [('mica', da), ('pool', ca)]:
            m = self.models[name]
            x, y, h = points(m)
            z = m.recover(x, y.copy(), h)
            clean = audit.detail(m, x, z)
            check(clean['error'], 0.)
            self.assertGreater(clean['floor'].min(), 0)
            for key in ['q_sc', 'feed_mica', 'toll_salt' if name == 'pool' else 'unassigned']:
                with self.subTest(name=name, key=key):
                    damaged = dict(z, **{key: z[key] + .001})
                    self.assertGreater(audit.detail(m, x, damaged)['error'].min(), 1e-5)
            x[:, 1] = 1.
            stressed = m.recover(x, y.copy(), h)
            check(levels(stressed, 'q').sum(1), y[:, 0])
            self.assertLess(audit.detail(m, x, stressed)['floor'].max(), 0)

    def test_second_order_equations_and_two_date_replay(self):
        # This checks internal identities at degree two, not path acceptance.
        for name, engine, audit in [('joint', rd.engine('joint'), da), ('pool', cp.engine(), ca)]:
            with self.subTest(name=name):
                fit = engine.Jets()
                fit.extend()
                m = fit.policy
                self.assertLess(abs(engine.quantities(m, 2)).max(), 1e-11)
                engine.prepare(m)
                policy = da.parent.op.au.rat.Frozen(m, False)
                x = m.base[None].copy()
                x[0, 1] += .003
                raw = next(audit.audit(m, x, policy))['raw']

                def residuals(state):
                    now = policy(state)
                    nxt = m.successors(state, now).reshape(-1, m.ns)
                    future = {k: v.reshape(len(state), len(m.prob), *v.shape[1:])
                              for k, v in policy(nxt).items()}
                    values = m.conditions(state, now, future, False).reshape(-1, m.nu)
                    return values, now, nxt

                r, z, nxt = residuals(x)
                for i, key in [(3, 'E09.production_foc'), (20, 'due_shadow'), (21, 'activation')]:
                    check(r[0, i], raw[key])
                for key in ['E33.budget_I', 'E33.budget_D', 'current_marginal', 'next_marginal']:
                    check(raw[key], 0.)
                branch, f, _ = residuals(nxt)
                w = m.prob * m.p.beta * (f['consumption'][:, 2] / z['consumption'][0, 2])**(-m.p.gamma[2])
                combined = r[0, 5] + (1 - m.late) * r[0, 20] + m.late * (w @ branch[:, 20])
                check(audit.replay().au.two_step(m, x, policy), combined)


if __name__ == '__main__':
    unittest.main()
