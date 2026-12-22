"""Small portable checks for the fixed and endogenous processing comparisons."""
import unittest

import numpy as np

from scripts.lc_evidence import toll_choice_audit as audit


tc = audit.tc
KEY = '214_buffer_free'


def allocation(m, x, z):
    """Primal KKT with six unknown outputs and one or two equality constraints."""
    total = z['q'][0]
    dm = m.p.m_bar*np.expm1(x[0, 1])
    ratio = m.c0.q/m.A
    unit = m.p.alpha_q*ratio**m.b
    t = m.theta*m.mix
    cap = z['active'][0]*np.r_[m.shares-t, t]
    slope = np.r_[m.slopes, np.full(3, m.b*unit/ratio)]
    tag = np.repeat([0., 1.], 3)
    H = np.diag(slope/cap) + m.xi*np.outer(tag, tag)
    b = unit - slope*ratio + dm*np.r_[m.expo, np.ones(3)] - m.xi*m.theta*total*tag
    X = (1-m.e)*x[0, 19] + m.e*((1-m.late)*z['c'][0]+m.late*x[0, 5])/m.p.inventory_survival
    h = 1 if m.flexible else 2
    eq = np.array([np.ones(6), tag])[:h]
    rhs = np.array([total, m.tau*X])[:h]
    K = np.block([[H, eq.T], [eq, np.zeros((h, h))]])
    sol = np.linalg.solve(K, np.r_[-b, rhs])
    return sol[:6], cap, (0. if m.flexible else -sol[-1]), X


def shock(m):
    x = np.tile(m.base, (16, 1))
    x[:, :4] += m.eps*m.p.shock_scales
    return x


class SixCells(unittest.TestCase):
    def test_primal_and_flexible_share(self):
        for key, spec in tc.CASES.items():
            with self.subTest(case=key):
                m = tc.Choice(spec)
                x = m.center[None].copy()
                x[0, 1] -= .007
                x[0, 19] *= .994
                controls = m.positive_anchor[None].copy()
                controls[0, [0, 2, 19]] *= [1.002, .998, .996]
                z = m.recover(x, controls, np.zeros((1, 3)))
                own = [z['q_'+k][0] - z['toll_'+k][0] for k in audit.ROUTES]
                toll = [z['toll_'+k][0] for k in audit.ROUTES]
                expected, cap, fee, batch = allocation(m, x, z)
                self.assertTrue(np.all((expected > 0) & (expected < m.usable*cap)))
                np.testing.assert_allclose(own+toll, expected, atol=1.e-13, rtol=0.)
                self.assertAlmostEqual(z['charge'][0], fee, places=13)
                self.assertAlmostEqual(z['fraction'][0], sum(toll)/batch, places=13)
                detail = audit.detail(m, x, z)
                self.assertLess(detail['error'][0], 1.e-12)
                self.assertGreater(detail['floor'][0], 0.)
                later = x.copy()
                later[:, 19] *= 1.02
                alt = m.recover(later, controls, np.zeros((1, 3)))
                if spec['flexible']:
                    self.assertAlmostEqual(z['toll'][0], alt['toll'][0], places=13)
                    self.assertGreater(abs(z['fraction'][0] - alt['fraction'][0]), .001)
                    self.assertAlmostEqual(z['fee'][0] + z['m'][0]/2, z['spot'][0], places=13)
                else:
                    self.assertAlmostEqual(alt['fraction'][0], m.tau, places=13)
                    self.assertGreater(abs(z['toll'][0] - alt['toll'][0]), 1.e-5)
                    self.assertGreater(abs(fee), 1.e-6)

    def test_infeasible_toll_not_clipped(self):
        m = tc.Choice(tc.CASES[KEY])
        x = m.center[None].copy()
        x[0, 19] *= .02
        z = m.recover(x, m.positive_anchor[None], np.zeros((1, 3)))
        self.assertGreater(z['toll'][0], z['batch_new'][0])
        self.assertLess(audit.detail(m, x, z)['floor'][0], 0.)


class FrozenChoice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e = tc.engine(KEY)
        obj = e.Jets()
        obj.extend()
        obj.extend()
        cls.m = obj.policy
        e.prepare(cls.m)
        cls.f = tc.tm.qp.frozen_class(e)(cls.m, False)

    def test_cash_and_ownership(self):
        m, f = self.m, self.f
        x = shock(m)
        z = f(x)
        self.assertGreater(np.ptp(z['fraction']), .001)
        self.assertGreater(np.ptp(z['toll']/z['q']), 1.e-5)
        self.assertLess(abs(z['charge']).max(), 1.e-13)
        seq = list(audit.audit(m, x, f))
        self.assertEqual(len(seq), 16)
        self.assertGreater(max(item['peak'] for item in seq), audit.PLAN['limit'])
        for item in seq:
            r = item['raw']
            self.assertGreater(item['floor'], 0.)
            self.assertEqual(item['peak'], max(map(abs, r.values())))
            for name in ('six_cells', 'six_cells_next', 'client_transition', 'earmarked_transition',
                         'book_transition', 'toll_choice', 'toll_choice_next', 'invoice', 'innovation',
                         'known', 'third', 'arrival', 'E33.budget_I', 'E33.budget_D', 'E33.budget_W'):
                self.assertLess(abs(r[name]), 1.e-12)
        # Alter a single use of funds. Each owner's independent budget must notice.
        for j, name in enumerate('WIDF'):
            damaged = dict(z, consumption=z['consumption'].copy())
            damaged['consumption'][7, j] += .0002
            errors = audit.detail(m, x, damaged)['errors']
            for owner in 'WIDF':
                k = 'E33.budget_'+owner
                self.assertAlmostEqual(errors[k][7]-seq[7]['raw'][k], .0002*(owner == name), places=13)
        # Replace the current title split by the stationary share, preserving total goods.
        wrong = m.tau*(z['client']+z['earmarked'])
        bad = dict(z, client=wrong, earmarked=z['earmarked']+z['client']-wrong)
        broken = list(audit.audit(m, x, f, bad))
        self.assertGreater(max(abs(v['raw']['client_transition']) for v in broken), 1.e-6)
        self.assertLess(max(abs(v['raw']['physical_supply']) for v in broken), 1.e-12)

    def test_dated_elimination_and_descendant_error(self):
        m, f = self.m, self.f
        x = shock(m)[[1, 10]]
        calls = []
        def observed(points):
            calls.append(points.copy())
            return f(points)
        direct = audit.two_step(m, x, observed)
        self.assertEqual([v.shape for v in calls], [(2, 23), (32, 23), (512, 23)])
        u = m.successors(x, f(x)).reshape(-1, 23)
        np.testing.assert_array_equal(calls[1], u)
        np.testing.assert_array_equal(calls[2], m.successors(u, f(u)).reshape(-1, 23))
        z, child = f(x), f(u)
        weights = (m.p.beta/16 * (child['consumption'][:, 2].reshape(2, 16)
                                   / z['consumption'][:, 2, None])**(-m.p.gamma[2]))
        now = list(audit.audit(m, x, f))
        later = list(audit.audit(m, u, f))
        first = np.array([a['raw']['E23.procurement_foc'] + (1-m.late)*a['raw']['due_shadow'] for a in now])
        next_shadow = np.array([v['raw']['due_shadow'] for v in later]).reshape(2, 16)
        np.testing.assert_allclose(direct, first + m.late*(weights*next_shadow).sum(1), atol=1.e-13, rtol=0.)
        def corrupt(points):
            r = f(points)
            if len(points) > 2:
                r['fraction'][15] += .003
            return r
        bad, intact = list(audit.audit(m, x, corrupt))
        self.assertAlmostEqual(bad['raw']['six_cells_next'], .003, places=12)
        self.assertLess(intact['raw']['six_cells_next'], 1.e-12)
        reports = []
        audit.two_step(m, x[:1], lambda points: corrupt(points) if len(points)==256 else f(points), reports)
        self.assertAlmostEqual(reports[0]['allocation_error'], .003, places=12)

    def test_fixed_against_prior_ledger(self):
        # Use identical trial choices for both auditors. This tests the equations,
        # with no claim that the free rule solves the fixed-share equilibrium.
        m = tc.Choice(tc.CASES['214_buffer_fixed'])
        x = shock(self.m)[[0, 7, 11]]
        def trial(points):
            y, h, err = self.f.adjusted(points)
            return dict(m.recover(points, y, h), settlement_error=abs(err).max(1))
        old = audit.ta.driver().au.replay().au
        a = list(old.audit(m, x, trial))
        b = list(audit.audit(m, x, trial))
        for left, right in zip(a, b, strict=True):
            for k in left['raw']:
                if k.startswith('E') or k in ('stock_interior', 'activation', 'due_shadow', 'plan_foc'):
                    self.assertAlmostEqual(left['raw'][k], right['raw'][k], places=12, msg=k)
        np.testing.assert_allclose(old.two_step(m, x, trial), audit.two_step(m, x, trial), atol=1.e-13, rtol=0.)

    def test_tapes_and_direct_gate(self):
        driver = audit.driver()
        tapes = dict(driver.tapes())
        for name, ref in audit.ta.driver().tapes():
            np.testing.assert_array_equal(tapes[name], ref)
        logs, checks = [], []
        driver.au.replay().follow(self.m, self.f, 'anchor', 1., tapes['matched'][:2, :3], logs, checks)
        self.assertEqual(len(logs), 6)
        self.assertTrue(all(0 < v['fraction'] < 1 for v in logs))
        self.assertEqual([v['branches'] for v in checks], [256])
        self.assertLess(checks[0]['allocation_error'], 1.e-12)
        self.assertGreater(checks[0]['minimum_slack'], 0.)
        # Artificially complete count record isolates each extra gate.
        probes = [dict(checks[0], t=i, absolute=0.) for i in [0, 34, 68]]
        record = dict(groups={k: dict(passed=t.size) for k, t in tapes.items()}, direct=probes)
        self.assertTrue(driver.passed(record))
        for key, value in [('minimum_slack', 0.), ('allocation_error', 2.e-8), ('settlement', 2.e-12)]:
            edited = [dict(probes[0], **{key: value}), *probes[1:]]
            self.assertFalse(driver.passed(dict(record, direct=edited)))
