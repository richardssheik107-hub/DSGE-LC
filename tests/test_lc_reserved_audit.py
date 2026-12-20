import unittest

import numpy as np

from scripts.lc_evidence import reserved, reserved_audit as ra


def fixed(m, changing=False):
    """A controlled off-solution test rule, not an estimated policy."""
    def rule(x):
        u = np.tile(m.positive_anchor, (len(x), 1))
        if changing:
            # Different payments and marginal utilities at t, t+1 and t+2.
            u[:, 0] *= np.exp(.4*x[:, 1])
            u[:, 2] *= np.exp(.8*x[:, 0]+.3*x[:, 1])
            u[:, 4] *= np.exp(.3*x[:, 0]-.6*x[:, 2])
            u[:, 8] *= np.exp(.3*x[:, 2])
            u[:, 9] *= np.exp(-.35*x[:, 0])
            u[:, 18] += .1*x[:, 1]
        return m.recover(x, u, np.zeros((len(x), 3)))
    return rule


def point(m):
    x = m.center[None, :].copy()
    x[0, :4] += m.eps[9]*m.p.shock_scales
    # Independent phasing: today uses a previously agreed quantity, not C_prev.
    x[0, 5] *= 1.02
    x[0, 19] *= .99
    return x


def next_period(m, x, z, policy):
    states = m.successors(x, z).reshape(-1, m.ns)
    values = policy(states)
    return states, values


class TestReservedAudit(unittest.TestCase):
    def test_anchor_current_equations_including_zero_lanes(self):
        interior, corner = 0, 0
        for config in reserved.designs():
            m = reserved.Reserved(**config)
            policy = fixed(m)
            r = next(ra.audit(m, m.center, policy))
            self.assertLess(r['peak'], 1e-10)
            self.assertGreater(r['floor'], 0.)
            self.assertLess(abs(ra.two_step(m, m.center, policy)[0]), 1e-10)
            if m.interior:
                interior += 1
                self.assertLess(abs(r['inventory']), 1e-10)
            else:
                corner += 1
                self.assertGreater(r['inventory'], 0.)
                self.assertAlmostEqual(r['raw']['corner_inventory'], 0.)
        self.assertEqual((interior, corner), (54, 36))

    def test_off_equilibrium_raw_orders_and_budgets(self):
        for advance in (0., .5, 1.):
            m = reserved.Reserved(**{**reserved.SCOPE['chosen'], 'advance': advance, 'notice': 1})
            x, policy = point(m), fixed(m, changing=True)
            z = policy(x)
            u, f = next_period(m, x, z, policy)
            r = next(ra.audit(m, x, policy, z))
            raw = r['raw']
            folded = {k: v[None, ...] for k, v in f.items()}
            conditions = m.conditions(x, z, folded, scaled=False)
            for key, j in (('E09.production_foc', 3), ('E23.procurement_foc', 5),
                           ('plan_foc', 18), ('stock_interior', 19), ('due_shadow', 20)):
                self.assertAlmostEqual(raw[key], conditions[j], places=12)
            # Three bonds recovered from separate gross bills. Market clearing puts
            # the off-solution resource discrepancy into the fourth owner's budget.
            for key in ('E03.downstream_technology', 'E25.LC_market', 'E33.budget_I',
                        'E33.budget_D', 'E33.budget_W', 'prepaid_transition', 'future_accounts'):
                self.assertLess(abs(raw[key]), 1e-12, key)
            self.assertGreater(r['peak'], 1e-8)
            self.assertTrue(np.allclose(u[:, 19], (1-m.late)*z['c'][0]+m.late*x[0, 5]))

    def test_two_period_utility_derivative_holds_prices_fixed(self):
        # A private order changes next month's marginal product, both delivery
        # invoices, the storage bill, and next month's adjustment expense.
        for advance in (0., .5, 1.):
            m = reserved.Reserved(**{**reserved.SCOPE['chosen'], 'advance': advance})
            p, e, a, tau = m.p, m.e, m.loss, m.tau
            x, policy = point(m), fixed(m, changing=True)
            z = policy(x)
            u, f = next_period(m, x, z, policy)
            v, g = next_period(m, u, f, policy)
            O = z['c'][0]
            w1 = p.beta*m.prob*(f['consumption'][:, 2]/z['consumption'][0, 2])**-p.gamma[2]
            w2 = (p.beta**2*np.outer(m.prob, m.prob).ravel()
                  *(g['consumption'][:, 2]/z['consumption'][0, 2])**-p.gamma[2])

            def net(t, due, ref):
                bill = (1-tau)*t['spot']+tau*(t['fee']+.5*t['m'])
                return t['yb']*t['pb']*(due/ref)**p.alpha_c-(1-e)*due*bill

            def carry(t):
                normal = (1-tau)*t['spot']+tau*(t['fee']+.5*t['m'])
                return e/a*(normal-m.share*t['U']+p.storage_linear)

            def private_cost(buy):
                first = (1-m.late)*buy+m.late*x[0, 5]
                second = (1-m.late)*v[:, 5]+m.late*buy
                now = .5*p.adjustment_c*(buy-x[0, 5])**2+carry(z)[0]*first
                later = (.5*p.adjustment_c*(f['c']-buy)**2
                         +carry(f)*second.reshape(len(f['c']), -1)[:, 0]-net(f, first, u[:, 19]))
                return now+w1@later-w2@net(g, second, v[:, 19])

            h = 1e-6
            expected = (private_cost(O+h)-private_cost(O-h))/(2*h)
            check = ra.two_step(m, x, policy)[0]
            self.assertAlmostEqual(check, expected, places=8)
            # No solved order shadow enters this independent form.
            def altered(y):
                obj = policy(y)
                obj['shadow_due'] += .05
                return obj
            self.assertAlmostEqual(ra.two_step(m, x, altered)[0], check, places=13)

    def test_free_stock_and_output_derivatives(self):
        m = reserved.Reserved(**reserved.SCOPE['chosen'])
        p, a, d = m.p, m.loss, m.share
        x, policy = point(m), fixed(m, changing=True)
        z = policy(x)
        u, f = next_period(m, x, z, policy)
        r = next(ra.audit(m, x, policy, z))
        weights = m.prob*p.beta*(f['consumption'][:, 1]/z['consumption'][0, 1])**-p.gamma[1]

        def profit(t, state, q, inv, old_q, old_i):
            fixed_goods = t['earmarked']+t['client']
            shipped = q+a*old_i-inv-fixed_goods
            processing = t['toll']-t['client']
            service = t['fee']*processing+(t['fee']-d*t['U'])*t['client']
            sales = t['spot']*(shipped-processing)+(t['spot']-d*t['U'])*t['earmarked']
            costs = (t['w']*q/p.al+t['m']*(q-.5*t['toll'])+
                     p.alpha_q/(p.nu_q+1)*q*(q/t['capacity'])**p.nu_q+
                     .5*p.adjustment_q*(q-old_q)**2+
                     .5*m.k*(q-state[:, 17])**2+.5*m.u*np.maximum(0., d*shipped-a*old_i)**2+
                     .5*m.xi*(t['toll']-m.theta*q)**2+
                     p.storage_linear*inv+.5*p.storage_quadratic*inv**2)
            return sales+service-costs

        def total(dq, di):
            q, i = z['q'][0]+dq, z['inv'][0]+di
            return (profit(z, x, q, i, x[0, 4], x[0, 18])[0]
                    +weights@profit(f, u, f['q'], f['inv'], q, i))

        h = 1e-6
        self.assertAlmostEqual((total(h, 0)-total(-h, 0))/(2*h),
                               r['raw']['E09.production_foc'], places=8)
        self.assertAlmostEqual((total(0, -h)-total(0, h))/(2*h), r['inventory'], places=8)

    def test_wrong_owner_and_wrong_date_are_visible(self):
        m = reserved.Reserved(**reserved.SCOPE['chosen'])
        policy = fixed(m)
        x = m.center[None, :]
        z = policy(x)
        z['client'] += .001
        z['earmarked'] -= .001
        bad = next(ra.audit(m, x, policy, z))
        self.assertGreaterEqual(bad['peak'], .00099)
        self.assertGreater(abs(bad['raw']['E33.budget_D']), 1e-6)
        z = policy(x)
        z['due_next'] += .002
        self.assertAlmostEqual(next(ra.audit(m, x, policy, z))['raw']['due_transition'], .002)

    def test_corner_dual_violation_is_retained(self):
        m = reserved.Reserved(**{**reserved.SCOPE['chosen'], 'advance': 1., 'processing': 0.})
        self.assertFalse(m.interior)
        policy = fixed(m)
        z = policy(m.center[None])
        z['spot'] -= .01
        r = next(ra.audit(m, m.center, policy, z))
        self.assertLess(r['floor'], 0.)
        self.assertAlmostEqual(r['raw']['E24.inventory.dual_violation'], r['inventory'])
