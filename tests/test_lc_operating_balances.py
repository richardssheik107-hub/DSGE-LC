"""Public synthetic checks for the R7 goods ledger and dated forward-price bridge."""
from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import operating_balances as bal, operating_conditional_prices as pr


class OperatingBalanceTests(unittest.TestCase):
    def test_stationary_lots_and_off_center_revision(self):
        rule = bal.seven.rev.rule
        m = rule.Revised(rule.CASE)
        x, y = m.center.copy(), m.positive_anchor.copy()
        x[17] *= .97
        y[0] *= 1.025
        y[1] *= 1.04
        y[2] *= .993
        y[19] *= .98
        decisions = m.recover(x[None], y[None], np.zeros((1, 3)))
        z = {k: a[0] for k, a in decisions.items()}
        gaps = bal.accounts(m, x, z)
        self.assertLess(max(map(abs, gaps.values())), 1e-13)
        # Reassign physical inventory to the wrong owner while keeping the same total.
        z['client'] += .001
        z['earmarked'] -= .001
        wrong = bal.accounts(m, x, z)
        self.assertAlmostEqual(wrong['stock'], 0.)
        self.assertAlmostEqual(wrong['client_route'], -.001)
        self.assertAlmostEqual(wrong['own_route'], .001)
        z['revision'] += .002
        self.assertAlmostEqual(bal.accounts(m, x, z)['revision'], .004)

    def test_transition_uses_next_sign_and_all_pipeline_stages(self):
        m = bal.seven.op.jets.sr.Starts(bal.seven.op.jets.CASE)
        x, y = m.center.copy(), m.positive_anchor.copy()
        x[:4] += .002
        x[7:11] += [.001, -.002, .003, -.004]
        y[1] += .003
        y[2] -= .002
        y[19] += .003
        a = m.recover(x[None], y[None], np.zeros((1, 3)))
        z = {k: v[0] for k, v in a.items()}
        future = m.successors(x[None], a)[0]
        for i, point in enumerate(future):
            check = bal.transition(m, x, z, point, i)
            self.assertLess(max(map(abs, check.values())), 1e-14)
        self.assertGreater(bal.transition(m, x, z, future[1], 0)['transition'], 0.)
        for k in [6, 7, 8, 9, 10, 16, 17, 18, 19, 20]:
            altered = future[1].copy()
            altered[k] += .001
            self.assertAlmostEqual(bal.transition(m, x, z, altered, 1)['transition'], .001)

    def test_raw_pricing_residual_is_not_the_premium(self):
        raw = {k: -2e-10 for k in bal.FINANCIAL}
        raw.update({'settlement': 1e-12, 'E38.final_resources_redundant_audit': 0.})
        r = dict(error='', valid='True', peak='2e-10', binding=bal.FINANCIAL[0], floor='.01',
                 settlement='1e-12', resource='0', raw=json.dumps(raw))
        self.assertEqual(bal.raw_checks(r), (True, 2e-10))
        for bad in (dict(r, floor='0'), dict(r, peak='1e-10'), dict(r, resource='0.1')):
            with self.assertRaises(ValueError):
                bal.raw_checks(bad)
        r.update(error='infeasible', valid='False', raw=json.dumps(dict(message='infeasible')))
        self.assertEqual(bal.raw_checks(r), (False, None))


class ConditionalPriceTests(unittest.TestCase):
    def test_conditional_variance_and_opposite_basis_and_premium(self):
        children = [8.]*8+[12.]*8
        low = pr.prices(8., 11., children, 0)
        high = pr.prices(8., 11., children, 15)
        for v in (low, high):
            self.assertEqual(v['basis'], 3.)
            self.assertEqual(v['expected'], 10.)
            self.assertEqual(v['variance'], 4.)
            self.assertEqual(v['premium'], -1.)
            self.assertEqual(v['identity'], 0.)
        self.assertEqual(low['payoff'], -3.)
        self.assertEqual(high['payoff'], 1.)
        for bad in [children[:-1], children+[11.], children[:-1]+[np.nan]]:
            with self.assertRaises(ValueError):
                pr.prices(8., 11., bad, 0)

    def test_delivery_tape_and_failed_children(self):
        eps = np.array(list(product((-1., 1.), repeat=4)))
        m = SimpleNamespace(eps=eps, p=SimpleNamespace(shock_persistence=np.zeros(4),
                                                      shock_scales=np.ones(4)))
        tape = np.arange(69)[None, :] % 16
        history = {}
        for t in range(34, 63):
            state = np.zeros(20)
            state[:4] = eps[tape[0, t]]
            state[16] = 20+t-1
            history[0, t] = dict(spot=20+t+state[0], forward=20+t, state=state, valid=True)
        data = []
        for t in range(35, 63):
            for k in range(16):
                x = history[0, t]['state'].copy()
                x[:4] = eps[k]
                data.append(dict(path=0, t=t, selected=tape[0, t], sign=k, state=json.dumps(x.tolist()),
                                 previous=history[0, t-1]['spot'], spot=20+t+eps[k, 0],
                                 peak=1e-10, floor=.1, settle=0., failure=''))
        data[0].update(peak=2e-8, failure='residual')
        b = dict(id=0, count=448, failed=1)
        output = []
        self.assertEqual(pr.panel('O114', m, tape, history, b, data, output), 0.)
        self.assertEqual(len(output), 28)
        self.assertEqual((output[0]['t'], output[-1]['delivery']), (34, 62))
        self.assertEqual(output[0]['failed'], 1)
        self.assertEqual(output[0]['premium'], 1.)
        self.assertEqual(output[0]['variance'], 1.)
        for bad in (data[:-1], [data[1], *data[1:]], [dict(data[0], previous=10.), *data[1:]]):
            with self.assertRaises(ValueError):
                pr.panel('O114', m, tape, history, b, bad, [])


if __name__ == '__main__':
    unittest.main()
