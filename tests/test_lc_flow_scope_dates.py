"""Check single-change bounds against a direct primal, including the zero scale."""
from datetime import date
import copy
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import flow_scope_dates as solver
from scripts.lc_evidence.record import read


class TestFlowDates(unittest.TestCase):
    def test_support(self):
        rng = np.random.default_rng(2026122207)
        for n in [3,8,27]:
            v = rng.uniform(.3,.7,(193,n))
            s = rng.uniform(.2,2.,n)
            for i in range(n-1):
                sign = np.sign(s[i+1]-s[i])
                primal = linprog(-sign*(v[:,i+1]-v[:,i]),A_ub=v.T,b_ub=s,method='highs-ds')
                self.assertTrue(primal.success)
                actual,gap = solver.support(v,s,i)
                self.assertLess(gap,1.e-7)
                self.assertAlmostEqual(actual,sign*max(0,abs(s[i+1]-s[i])+primal.fun),places=7)

    def test_other_dates_still_bind(self):
        v = np.array([[1.,3.,20.]])
        s = np.array([1.,3.,1.])
        self.assertAlmostEqual(solver.support(v,s,0)[0],1.9)
        self.assertAlmostEqual(solver.support(v,s,1)[0],-2.)
        self.assertEqual(solver.support(v,np.ones(3),0)[0],0.)
        self.assertAlmostEqual(solver.support(v,np.array([1.,3.,20.]),0)[0],0.)

    def test_holiday(self):
        stamps = [date.fromisoformat(t+'-25') for t in solver.months('2023-07','2025-09')]
        self.assertEqual(solver.omissions(stamps)['holiday'],[6,18])
        stamps[18] = date(2025,2,6)
        self.assertEqual(solver.omissions(stamps)['holiday'],[6,17])
        self.assertEqual(solver.omissions(stamps)['feb'],[6,18])

    def test_publication(self):
        record = solver.validate(read(solver.OUT))
        changed = copy.deepcopy(record)
        changed['panels']['weekly_nearest']['masks']['holiday']['both']['lower'] = .99
        with self.assertRaises(ValueError):
            solver.validate(changed)
        for data in record['panels'].values():
            self.assertEqual(data['down']['month'],'2023-09')
            mask = data['masks']['holiday']
            self.assertGreater(mask['dispatch']['value'],.12)
            self.assertGreater(mask['both']['value'],.06)
            self.assertLess(mask['enlarge']['value'],1.e-7)


if __name__=='__main__':
    unittest.main()
