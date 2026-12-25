import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import live_cohort_turnover as t


class CohortTurnover(unittest.TestCase):
    def test_missing_level_keeps_production(self):
        flow = np.array([[1.,2.,3.,4.],[10.,20.,30.,40.],[1.,1.,1.,1.]])
        stock = np.array([3.,7.,6.])
        data = stock,stock,np.ones(3),flow,flow,np.arange(3)
        kept = t.omit(data,1)
        self.assertIs(kept[3],flow)
        result = t.lots(kept[3],kept[-1],3,'common')
        np.testing.assert_array_equal(result,[[10,10,10],[4,104,114]])
        by_route = t.lots(kept[3],kept[-1],3,'routes').reshape(2,4,3)
        np.testing.assert_array_equal(result,by_route.sum(1))

    def test_cohort_mass_is_not_reusable(self):
        x = np.ones((3,4))
        q = np.full(3,100.)
        A,b,_ = t.design((q,q,q,x,x,np.arange(3)),1.,2,'routes',True)
        v = np.r_[[1.,1.,0.],np.tile([.5,.5],4),0.]
        self.assertLessEqual(max(A@v-b),0.)
        v[3] += .1
        self.assertGreater(max(A@v-b),0.)
        v[3] -= .1
        v[2] = 2.
        self.assertGreater(max(A@v-b),0.)

    def test_zero_horizon_primal_and_dual(self):
        stock = np.array([3.,7.])
        q = np.full(2,10.)
        x = np.ones((2,4))
        data = stock,stock,q,x,x,np.arange(2)
        params = SimpleNamespace(success=True,x=np.array([.5]),
                                 ineqlin=SimpleNamespace(marginals=np.array([0.,0.,0.,-1.])))
        with patch.object(t,'linprog',return_value=params):
            v = t.solve(data,.2,0,'common',False)
            self.assertEqual(v['status'],'excluded')
            self.assertAlmostEqual(v['lower'],.5)
            params.ineqlin.marginals *= 0.
            with self.assertRaises(ValueError):
                t.solve(data,.2,0,'common',False)

    def test_public_screen(self):
        report = t.validate(t.read(t.OUT))
        self.assertEqual(sum(k['status'].count('possible') for k in report['cases']),122)
        self.assertEqual(sum(k['omissions'][0] for k in report['cases']),313)
        long = [k for k in report['cases'] if k['window']=='long']
        for k in long:
            self.assertEqual(k['status'][-1],'possible' if k['opening'] else 'excluded')
            self.assertEqual(k['omissions'][int(k['opening'])],22)
        report['cases'][0]['omissions'][0] += 1
        with self.assertRaises(ValueError):
            t.validate(report)
