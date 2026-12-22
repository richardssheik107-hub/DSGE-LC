"""Public, small-scale checks. No production archives or fitted coefficients required."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import feed_audit as audit


CASES = audit.fj.CASES
DIRECT = '214_buffer_peak_4_joint_direct'
BUFFER = 'same_all_peak_4_joint_buffer'


def plant(m, state, controls):
    """Free own-output KKT at fixed batch with current receipts expensed on use."""
    a = controls[19:22]
    total, order = controls[0], controls[2]
    due = (1-m.late)*order+m.late*state[5]
    t = m.tau*((1-m.e)*state[19]+m.e*due/m.loss)
    dedicated = m.mix*m.ded
    natural = m.shares-dedicated
    cap = natural*a
    mean = natural[:2]*m.c0.q
    dm = m.p.m_bar*np.expm1(state[1])
    r = m.c0.q/m.A
    mu = m.p.alpha_q*r**m.b
    # Solve directly for physical self-owned quantities and the multiplier.
    # In direct mode the Hessian includes the material diversion costs.
    diag = m.slopes/cap+np.r_[m.kR/mean, 0.]
    constant = mu-m.slopes*r+dm*m.expo-np.r_[m.kR, m.kR, 0.]
    lhs = np.block([[np.diag(diag), -np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]])
    x = np.linalg.solve(lhs, np.r_[-constant, total-t])
    own, price = x[:3], x[3]
    use = own[:2]/mean
    toll = m.mix*t
    y = np.r_[own, toll]
    cap = np.r_[cap, a*dedicated]
    speeds = y/cap
    slopes = np.r_[m.slopes, np.repeat(mu*m.b/r, 3)]
    d = speeds-r
    cell = np.sum(cap*(mu*r/(1+m.b)+mu*d+.5*slopes*d*d))
    material = dm*(own@m.expo+t)
    extra = .5*m.kR*mean@((use-1.)**2)
    k = state[6]+state[9:11]@m.p.ramp_weights
    hours = m.cscale*k*(a/k)**m.eta/m.eta+.5*m.chi*(a-state[20:23])**2/k
    bill = cell+material+extra+m.shares@hours
    charge = (mu+dm+(mu*m.b/r)*((speeds[3:]-r)@m.mix)-price
              +m.xi*(t-m.theta*total))
    return own, use, price, bill, charge


def point(m):
    x, y = m.center.copy(), m.positive_anchor.copy()
    x[1] += .005
    x[5] *= .987
    x[19] *= 1.007
    x[20:23] *= [.993, .998, 1.003]
    y[[0, 2, 19, 20, 21]] *= [1.002, 1.003, 1.005, .996, 1.001]
    return x, y


def first(m, i):
    x = m.base[None].copy()
    x[:, :4] += m.eps[i]*m.p.shock_scales
    return x


class Ledgers(unittest.TestCase):
    def test_direct_kkt_purchase_and_cost_derivatives(self):
        for k, spec in CASES.items():
            if spec['storage']:
                continue
            with self.subTest(key=k):
                m = audit.fj.model(spec)
                x, y = point(m)
                own, use, unit, value, charge = plant(m, x, y)
                y[22:24] = np.exp(use-1.)
                z = m.recover(x[None], y[None], np.zeros((1, 3)))
                details = audit.detail(m, x[None], z)
                self.assertLess(details['error'][0], 2.e-13)
                self.assertGreater(details['floor'][0], 0.)
                self.assertAlmostEqual(z['line_expense'][0]+m.p.m_bar*np.expm1(x[1])*y[0], value, 13)
                self.assertAlmostEqual(z['charge'][0], charge, 13)
                np.testing.assert_allclose(z['raw_use'][0], use, rtol=0., atol=2.e-14)
                np.testing.assert_allclose(z['raw_buy'][0], use, rtol=0., atol=2.e-14)
                s = audit.attach(m, z)
                np.testing.assert_allclose([s['own_'+i][0] for i in audit.ROUTES], own, rtol=0., atol=2.e-14)
                self.assertEqual(float(s['reserve_level_sc'][0]), 0.)
                self.assertGreater(float(s['physical'][0]), 0.)
                # Envelope theorem, holding fixed the running-cost parameters
                # but reallocating route tonnes after each infinitesimal change.
                def derivative(j):
                    h = np.zeros(len(y))
                    h[j] = 1.e-6
                    return (plant(m, x, y+h)[3]-plant(m, x, y-h)[3])/(2.e-6)
                self.assertAlmostEqual(derivative(0), unit, 8)
                for j in range(3):
                    self.assertAlmostEqual(derivative(19+j), m.shares[j]*details['entry'][0, j], 8)

    def test_receipts_independent_of_prepaid_and_client_goods(self):
        for key, spec in CASES.items():
            if not spec['storage']:
                continue
            with self.subTest(key=key):
                m = audit.fj.model(spec)
                x, y = point(m)
                y[22:24] = np.exp([.003, -.004])
                x[25:27] = [-.01, .02]
                z = m.recover(x[None], y[None], np.zeros((1, 3)))
                s = audit.attach(m, z)
                d = audit.detail(m, x[None], z)
                self.assertLess(d['error'][0], 1.e-12)
                self.assertGreater(d['floor'][0], 0.)
                self.assertGreater(z['toll'][0], 0.)
                for i, name in enumerate(audit.ORES):
                    used = (s['q_'+name]-s['toll_'+name])/m.feed0[i]
                    expected = 1.+x[25+i]+1.+np.log(y[22+i])-used
                    self.assertAlmostEqual(used[0], s['use_'+name][0], 13)
                    self.assertAlmostEqual(expected[0], s['reserve_level_'+name][0], 13)
                x[25] = -1.1
                z = m.recover(x[None], y[None], np.zeros((1, 3)))
                self.assertLess(audit.detail(m, x[None], z)['floor'][0], 0.)

    def test_wrong_dispatch_and_exogenous_loss_not_absorbed(self):
        m = audit.fj.model(CASES[BUFFER])
        x, y = point(m)
        z = m.recover(x[None], y[None], np.zeros((1, 3)), np.array([[.01, .02]]))
        d = audit.detail(m, x[None], z)
        self.assertAlmostEqual(d['errors']['no_extra_shock_mica'][0], .02)
        self.assertGreater(d['error'][0], .01)
        z = m.recover(x[None], y[None], np.zeros((1, 3)))
        z['q_sc'] += .0002
        z['q_mica'] -= .0002
        d = audit.detail(m, x[None], z)
        self.assertAlmostEqual(d['errors']['own_total'][0], 0., 14)
        self.assertGreater(abs(d['errors']['use_sc'][0]), .001)
        self.assertGreater(abs(d['errors']['marginal_mica'][0]), .0001)

    def test_driver_design_matches_original(self):
        reference = audit.prior.driver()
        for degree in [5, 6]:
            driver = audit.driver(degree)
            self.assertEqual(driver.PLAN['order'], degree)
            self.assertEqual(set(driver.PLAN['designs']), set(CASES))
            self.assertTrue(set(audit.FIELDS).issubset(driver.au.FIELDS))
            self.assertTrue(set(reference.au.FIELDS).issubset(driver.au.FIELDS))
            self.assertEqual(driver.PLAN['checks'], [0, 34, 68])
            self.assertEqual(driver.PLAN['limit'], 1.e-8)
            self.assertEqual(driver.PLAN['settlement'], 1.e-12)
            self.assertEqual(sum(t.size for _, t in driver.tapes()), 2776)
            for (name, t), (tag, u) in zip(driver.tapes(), reference.tapes(), strict=True):
                self.assertEqual(name, tag)
                np.testing.assert_array_equal(t, u)
        with self.assertRaises(ValueError):
            audit.driver(3)


class FrozenLowDegree(unittest.TestCase):
    """T3 test fixtures, never presented as production solutions."""
    @classmethod
    def setUpClass(cls):
        cls.fixture = {}
        for key in [DIRECT, BUFFER]:
            engine = audit.fj.engine(key)
            obj = engine.Jets()
            obj.extend()
            obj.extend()
            m = obj.policy
            engine.prepare(m)
            cls.fixture[key] = m, audit.prior.pa.qp.frozen_class(engine)(m, False)

    def test_same_function_and_all_original_rows(self):
        for key, (m, f) in self.fixture.items():
            with self.subTest(key=key):
                x = np.vstack([first(m, 2), first(m, 13)])
                if m.storage:
                    x[:, 25:] = [[.004, -.001], [.0015, -.002]]
                calls = []

                def record(a):
                    calls.append(a.copy())
                    return f(a)

                reports = list(audit.audit(m, x, record))
                self.assertEqual([len(a) for a in calls], [2, 32])
                self.assertEqual(calls[1].shape[1], m.ns)
                z = f(x)
                nxt = m.successors(x, z)
                np.testing.assert_array_equal(calls[1], nxt.reshape(-1, m.ns))
                for i, result in enumerate(reports):
                    raw = result['raw']
                    self.assertLess(raw['reduced_crosscheck'], 2.e-12)
                    self.assertGreater(result['floor'], 0.)
                    self.assertAlmostEqual(result['forecast'], np.mean(f(nxt[i])['spot']), 13)
                    self.assertAlmostEqual(result['peak'], max(map(abs, raw.values())), 15)
                    for k in ['W', 'I', 'D', 'F']:
                        self.assertIn('E33.budget_'+k, raw)
                        self.assertIn('next_budget_'+k, raw)
                    for k in audit.ORES:
                        self.assertIn(('reserve_euler_' if m.storage else 'direct_')+k, raw)
                    self.assertIn('E10_E12_E29_E30.transition_branch_15[0]', raw)

    def test_second_date_residuals_equal_discounted_one_step_errors(self):
        m, f = self.fixture[BUFFER]
        x = first(m, 10)
        x[:, 25:] = [[.0015, -.002]]
        calls, extra = [], []

        def logged(a):
            calls.append(len(a))
            return f(a)

        direct = audit.two_step(m, x, logged, extra)[0]
        self.assertEqual(calls, [1, 16, 256])
        z = f(x)
        y = m.successors(x, z)[0]
        child = f(y)
        w = m.p.beta*(child['consumption']/z['consumption'])**(-np.array(m.p.gamma))/16
        r = next(audit.audit(m, x, f))['raw']
        nxt = [v['raw'] for v in audit.audit(m, y, f)]
        # Eliminate the intermediate multipliers independently with the raw residuals.
        target = r['E23.procurement_foc']+(1-m.late)*r['due_shadow']
        target += m.late*(w[:, 2]@np.array([b['due_shadow'] for b in nxt]))
        self.assertAlmostEqual(direct, target, 12)
        for j, key in enumerate(audit.ORES):
            name = 'reserve_euler_'+key
            target = r[name]+w[:, 1]@np.array([b[name] for b in nxt])
            self.assertAlmostEqual(extra[0]['ore_residuals'][j], target, 12)
        self.assertGreater(extra[0]['minimum_slack'], 0.)

    def test_changed_child_price_consumption_and_cash(self):
        m, f = self.fixture[BUFFER]
        x = first(m, 11)
        z = f(x)
        ref = next(audit.audit(m, x, f, z))['raw']

        def fault(y):
            a = f(y)
            a['raw_rho'][-1, 0] += .003
            a['next_bonds'][1, 2] += .0002
            a['next_bonds'][1, 1] -= .0002
            return a

        raw = next(audit.audit(m, x, fault, z))['raw']
        y = m.successors(x, z)[0]
        ratio = f(y)['consumption'][-1, 1]/z['consumption'][0, 1]
        effect = -.003*m.p.beta*ratio**(-m.p.gamma[1])/16
        self.assertAlmostEqual(raw['reserve_euler_sc']-ref['reserve_euler_sc'], effect, 13)
        self.assertGreater(raw['next_arrival_foc_sc'], .00299)
        self.assertGreater(raw['next_budget_D'], .0001)
        self.assertGreater(raw['next_budget_I'], .0001)

    def test_short_tape_and_corrupted_history(self):
        for key, (m, f) in self.fixture.items():
            with self.subTest(key=key):
                tape = np.array([[14, 7, 12], [3, 5, 8]])
                series, direct = [], []
                r = audit.driver().au.replay()
                result = r.follow(m, f, 'anchor', 1., tape, series, direct)
                self.assertEqual(len(series), 6)
                self.assertEqual(result['requested'], 6)
                self.assertFalse(all(t['valid'] for t in series))  # Do not loosen the gate for T3.
                self.assertEqual([s['t'] for s in direct], [0])
                self.assertEqual(direct[0]['branches'], 256)
                self.assertLess(result['state_link'], 1.e-13)
                self.assertTrue(all(k in series[0] for k in audit.FIELDS))
                self.assertAlmostEqual(series[0]['opening_level_sc'], float(m.storage))
                row = series[-1]
                original = json.loads(row['state'])
                for j in [0, 4, 11, 15, 19, 21, 23, 24, m.ns-1]:
                    state = original.copy()
                    state[j] += .0001
                    row['state'] = json.dumps(state)
                    self.assertAlmostEqual(audit.link_error(m, series, tape), .0001, 12)


if __name__ == '__main__':
    unittest.main()
