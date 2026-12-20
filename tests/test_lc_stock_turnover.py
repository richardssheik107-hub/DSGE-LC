import unittest
from datetime import date, timedelta
from itertools import product

import numpy as np

from scripts.lc_evidence import stock_turnover as st, stock_turnover_support as support
from scripts.lc_evidence.record import read


class TestStockTurnover(unittest.TestCase):
    def test_every_free_path_and_binding_age(self):
        q = np.ones(4)
        s = np.array([.8, 1.45, .7, .8])
        c, j = st.uniform_box(q, s, .9)
        self.assertAlmostEqual(c, .3)
        self.assertEqual(j, 0)
        for path in product((0., c), repeat=4):
            ledger = st.construct(q, s, .9, np.array(path))
            np.testing.assert_allclose(ledger[:, :3].sum(axis=1), s)
            self.assertGreaterEqual(ledger.min(), -1e-12)
            np.testing.assert_allclose(ledger[1:, -1], q[1:]+.9*s[:-1]-s[1:])
        with self.assertRaises(ValueError):
            st.construct(q, s, .9, np.array([.31, 0., 0., 0.]))

    def test_fixed_and_time_varying_restrictions(self):
        q = np.ones(7)
        s = np.array([.5, 1., .5, 1., .5])
        go = lambda target: st.solve(q, s, 1., 2, 'fresh', target, .1)[0]['value']
        # Fixed production makes fixed curves a constant plus a free band.
        self.assertAlmostEqual(go('uniform_error'), .2)
        # With two cohorts contributing, each can move by half the .4 gap.
        self.assertAlmostEqual(go('max_step'), .2)
        X = st.lag_matrix(q, len(s), 2, 1.)
        pair = st.two_dates(X, s, .1, ['2001-01']*len(s))
        self.assertAlmostEqual(pair['lower'], .2)

    def test_observational_equivalence_with_fixed_rules(self):
        q = np.array([1.2, 1.0, 1.2, .95, 1.4, .8, 1.2, 1.1])
        X = st.lag_matrix(q, 6, 2, .98)
        s = (X@np.array([.6, .3]))*q[-6:]
        for f in (0., .2):
            for mode in ('fresh', 'roll'):
                r, _, _ = st.solve(q, s, .98, 2, mode, 'uniform_error', f, np.full(len(q), f))
                self.assertAlmostEqual(r['value'], 0.)
            curve = st.train(X, s/q[-6:]-f, 1.-f)
            np.testing.assert_allclose(curve, [.6-f, .3], atol=1e-10)

    def test_conditional_split_no_lookahead(self):
        q = np.arange(1., 14.)
        s = np.arange(1., 11.)
        f = np.full(len(s), .05)
        forecast, fitted = st.conditional(q, s, .99, 3, 6, f, .1)
        q2, s2, f2 = q.copy(), s.copy(), f.copy()
        q2[-3:] *= 2
        s2[6:] *= 5
        f2[7:] *= 2
        second, unchanged = st.conditional(q2, s2, .99, 3, 6, f2, .1)
        np.testing.assert_allclose(fitted, unchanged)
        np.testing.assert_allclose(forecast[:7], second[:7])
        self.assertGreater(np.max(abs(forecast[7:]-second[7:])), .1)

    def test_single_date_formula_and_removal(self):
        q = np.ones(6)
        s = np.array([.7, 1.5, .6, .8, .7])
        # t+1 orders can use at most shipment Q_{t+1}+a S_t−S_{t+1}.
        for a, tau in product((1., .99), (0., .5, 1.)):
            due = q[2:]+a*s[:-1]-s[1:]
            if tau:
                due = np.minimum(due, q[2:]/tau)
            target = max(0., max((s[:-2]-(1-tau)*due[:-1]/a)/q[1:-2]))
            r = support.dispatch(q, s, a, 0., tau, None)
            self.assertAlmostEqual(r['value'], target)
            other = support.dispatch(q, s, a, 0., tau, None, omit=1)
            self.assertLessEqual(other['value'], r['value']+1e-12)
        # A missing survey affects both adjacent dispatch measurements.
        for middle in (.4, 1.2):
            x = s.copy()
            x[1] = middle
            self.assertAlmostEqual(support.dispatch(q, x, 1., 0., 0., None, 1)['value'], 0.)

    def test_two_due_dates_do_not_use_new_orders(self):
        q = np.ones(6)
        s = np.full(5, .9)
        late, toll = .25, .5
        # .4 of output ordered, all available for full first delivery
        # and the second delivery of the already-placed tranche only.
        for unit in (1., 1e6):
            r = support.dispatch(q*unit, s*unit, 1., late, toll, .4)
            self.assertAlmostEqual(r['value'], .9-(1-toll)*.4*(1+late))

    def test_no_weekly_bridge(self):
        start = date(2024, 1, 1)
        q = {start+timedelta(days=i): 1. for i in (0, 7, 14, 28, 35, 42, 49, 56)}
        windows = list(support.exact_weeks(q, q, 4))
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0][0], start+timedelta(days=56))
        X = np.full((2, 4), .25)
        r = support.fixed_error(X, np.array([.6, 1.2]), .1)
        self.assertAlmostEqual(r['value'], .25)

    def test_registered_checks(self):
        report = st.validate(read(st.OUT))
        self.assertEqual(report['programs'] + report['dispatch_programs'] + report['weekly_programs'], 2553)
        self.assertEqual([v['n'] for v in report['weekly']['panels']], [64, 42, 26])
        for test in report['holdout']:
            for c in test['curves']:
                self.assertGreater(min(c['zero']['rmse'], c['R7']['rmse'][0]), test['stock']['rmse'])
