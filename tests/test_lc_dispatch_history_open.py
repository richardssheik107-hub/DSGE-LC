"""Synthetic, portable checks of the #723 bridge. No licensed values or solvers."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_history_open as module


def example():
    m, p, d = '2024-01', '2024-02', '2024-03'
    data = {m: dict(mysteel=12, conservative_day='2024-02-07'),
            p: dict(close=11, spot=10, basis=math.log(1.1), day='2024-02-20',
                    contract=module.early.curve.name(d,0))}
    plans = {m: dict(actual=40, release='2024-02-06', url='u'),
             p: dict(plan_time='2024-02-06', plan_url='u', prior_matches_previous='1',
                     plan=42, prior=40, actual=48, release='2024-03-07', url='v'),
             d: dict(plan_time='2024-03-07', plan_url='v', prior_matches_previous='1',
                     plan=51, prior=48)}
    targets = {d: dict(opening_month=m,root=p,sample_note='',group='candidate',
                       q_release='2024-02-06',deadline='2024-03-07',
                       opening=.3,plan_log=math.log(51/48))}
    return d, data, plans, targets


def system():
    m = SimpleNamespace(now=.25, later=.75, end=0., primitive=(.08,.12),
                        p=SimpleNamespace(shock_persistence=(.5,.25)))
    return SimpleNamespace(m=m)


def tangent(k):
    return {'1': dict(level=[k*.01, .01], J=[[1., 0.], [0., 1.]])}


class HistoryOpen(unittest.TestCase):
    def test_scope(self):
        module.check_plan()
        self.assertNotIn('2025-04', module.DAYS)
        self.assertEqual(module.DAYS[3:], ('2024-05','2024-06'))

    def test_no_target_outcomes_needed(self):
        d,data,plans,targets = example()
        v = module.observation(d,data,plans,targets)
        self.assertEqual(v['ratio'], 42/40)
        self.assertEqual(v['cover'], 12/40)
        self.assertEqual(v['signal'], [math.log(51/48), math.log(11/10)])
        data[d] = dict(close=-1,spot=-1,mysteel=-1)
        plans[d]['actual'] = -1
        self.assertEqual(v, module.observation(d,data,plans,targets))

    def test_clock_and_issue_guards(self):
        for index,month,key,value in ((1,'2024-01','conservative_day','2024-03-07'),
                                      (1,'2024-02','contract','wrong'),
                                      (2,'2024-02','actual',42),
                                      (2,'2024-03','plan_url','u'),
                                      (3,'2024-03','group','frozen')):
            args = example()
            args[index][month][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.observation(*args)

    def test_common_tangent_and_one_lag(self):
        rows = [tangent(i) for i in range(8)]
        term = module.proposal(system(),[1.,-1.],rows)
        np.testing.assert_allclose(term['unchanged'], [.035,.01])
        np.testing.assert_allclose(term['radii'], [.07,.03])
        np.testing.assert_allclose(term['delta'], [.07,-.03])
        self.assertEqual(term['response']['status'], 'separated')
        with self.assertRaises(ValueError):
            module.proposal(system(),[1.,-1.],rows[:-1])

    def test_equal_weight_before_projection(self):
        values = [tangent(i) for i in range(8)]
        values[0]['1']['J'][0][0] = 9.
        term = module.proposal(system(), [.055,.01], values)
        np.testing.assert_allclose(term['delta'], [.01,0.], atol=1e-12)
        self.assertEqual(term['response']['status'],'reachable')
