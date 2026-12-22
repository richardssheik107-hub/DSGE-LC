"""76. Local identities and independent public-record checks. No licensed paths."""
import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from scripts.lc_evidence import stock_adjust_bridge as br
from scripts.lc_evidence.record import read

p, a, l = br.paths, br.paths.sa, br.paths.lin


class TestInventoryCost(unittest.TestCase):
    def test_two_date_marginal_and_budget(self):
        m = a.Adjustment(4.)
        x = m.center[None].copy()
        u = m.positive_anchor[None].copy()
        h = np.zeros((1, 3))
        self.assertEqual(m.recover(x, u.copy(), h)['adjustment'][0], 0.)
        u[0, 17] += .001
        now = m.recover(x, u.copy(), h)
        base = a.sr.Starts.recover(m, x, u.copy(), h)
        k = 4*m.c0.spot/m.c0.q
        fee = .5*k*.001**2/base['bond_price'][0]
        np.testing.assert_allclose(now['next_bonds']-base['next_bonds'], [[0., -fee, 0., fee]], atol=1e-14)
        self.assertAlmostEqual(now['raw_bond_sum'][0]-base['raw_bond_sum'][0], -fee, 13)
        y = m.successors(x, now)[0]
        plus = np.tile(m.positive_anchor, (16, 1))
        plus[:, 17] += .0004*m.eps[:, 0]
        plus[:, 8] *= 1 + .01*m.eps[:, 0]
        f = m.recover(y, plus, np.zeros((16, 3)))
        child = {j: v[None] for j, v in f.items()}
        actual = m.conditions(x, now, child, False) - a.sr.Starts.conditions(m, x, now, child, False)
        self.assertEqual(np.flatnonzero(abs(actual)>1e-14).tolist(), [19])
        weight = m.p.beta * (now['consumption'][0, 1]/f['consumption'][:, 1])**m.p.gamma[1]
        def charge(stock):
            return .5*k*((stock-x[0, 18])**2 + np.mean(weight*(f['inv']-stock)**2))
        today = now['inv'][0]
        numerical = (charge(today+1.e-6)-charge(today-1.e-6))/2.e-6
        self.assertAlmostEqual(actual[19], numerical, 11)
        normalized = m.conditions(x, now, child)-a.sr.Starts.conditions(m, x, now, child)
        self.assertAlmostEqual(normalized[19], numerical/m.pref, 11)

    def test_independent_ledger_detects_corrupt_cost(self):
        m = a.Adjustment(4.)
        x = m.center[None].copy()
        def rule(points):
            u = np.tile(m.positive_anchor, (len(points), 1))
            u[:, 17] += .0003
            return m.recover(points, u, np.zeros((len(points), 3)))
        z = rule(x)
        first = next(p.au.audit(m, x, rule, z))['raw']
        self.assertLess(abs(first['E33.budget_I']), 1.e-13)
        self.assertLess(abs(first['current_cost_I']), 1.e-13)
        z['adjustment'][0] += .001
        def corrupt_next(points):
            v = rule(points)
            v['adjust_deriv'][9] += .003
            return v
        other = next(p.au.audit(m, x, corrupt_next, z))['raw']
        self.assertAlmostEqual(other['current_cost_I'], .001, 12)
        self.assertAlmostEqual(other['next_marginal_I'], .003, 12)
        self.assertAlmostEqual(other['stock_interior'], first['stock_interior'], 12)

    def test_isolation_and_branch_coefficients(self):
        before = a.jets.state_terms
        obj = a.engine(1.)
        self.assertIs(a.jets.state_terms, before)
        self.assertNotIn('inventory_factor', a.jets.CASE)
        fit = obj.Jets()
        fit.extend()
        # Re-evaluate solved degree two, including all effective successor nodes.
        self.assertLess(abs(obj.quantities(fit.policy, 2)).max(), 1e-11)
        self.assertGreater(fit.policy.kI, 0)
        with self.assertRaises(ValueError):
            a.engine(-1.)

    def test_expected_moments_by_exhaustion(self):
        # Four time steps and two independent innovations admit direct enumeration.
        ir = np.zeros((4, 5, 4))
        ir[:, [0, 1, 3, 4], :2] = np.random.default_rng(76).normal(size=(4, 4, 2))
        ir[:, 2] = ir[:, 3]+ir[:, 4]
        expected = l.contrast(ir, 1, 3)
        tapes = np.array(list(product((-1, 1), repeat=8))).reshape(-1, 4, 2)
        y = np.zeros((len(tapes), 4, 3))
        for t in range(4):
            for lag in range(t+1):
                y[:, t] += tapes[:, t-lag] @ ir[lag, :3, :2].T
        change = np.diff(y, axis=1)
        actual = np.mean([np.cov(row.T) for row in change], axis=0)
        for j, key in enumerate(('sd_p', 'sd_q', 'sd_s')):
            self.assertAlmostEqual(expected[key]**2, actual[j, j], 11)
        self.assertAlmostEqual(expected['ps'], actual[0, 2]/np.sqrt(actual[0, 0]*actual[2, 2]), 11)
        self.assertAlmostEqual(expected['abs_p_bound'], abs(change[:, :, 0]).max(), 11)


class TestInventoryArchive(unittest.TestCase):
    def test_linear_portable(self):
        v = l.validate(read(l.OUT))
        self.assertEqual(len(v['cases']), 9)
        self.assertLess(v['baseline_error'], 1e-12)
        self.assertTrue(all(r['tests']['nonlinear_failures'] == 16 for r in v['cases']))
        first, fourth, high = [v['cases'][i]['windows']['monthly'] for i in [0, 5, 6]]
        self.assertLess(first['ps'], fourth['ps'])
        self.assertLess(fourth['ps'], 0)
        self.assertGreater(high['ps'], 0)
        self.assertGreater(fourth['pq'], 0)
        self.assertGreater(fourth['qs'], 0)
        self.assertLess(v['observed']['monthly'][0]['qs'], 0)
        damaged = deepcopy(v)
        damaged['cases'][5]['windows']['monthly']['stock_parts'][0] += 1.e-4
        with self.assertRaises(ValueError):
            l.validate(damaged)

    def test_tapes_and_frozen_baseline(self):
        v = p.validate(read(p.OUT))
        base = v['runs']['O114']['groups']['matched']['windows']['monthly']
        original = read(p.sc.OUT)['results']['monthly']['models']['O114']
        for k in ('pq', 'ps', 'qs', 'sd_ratio'):
            self.assertAlmostEqual(base[k], original[k], 7)
        damaged = deepcopy(v)
        damaged['runs']['inventory4']['groups']['matched']['passed'] -= 1
        with self.assertRaises(ValueError):
            p.validate(damaged)
        audit = br.validate(read(br.OUT))
        for trial in audit['results'].values():
            self.assertTrue(trial['all_pass'])
            self.assertEqual([row['zero_joint'] for row in trial['prices']], [0, 0])
            self.assertGreater(trial['impact'][0]['q'][1], 0.)
            self.assertLess(trial['impact'][1]['q'][2], 0.)


if __name__ == '__main__':
    unittest.main()
