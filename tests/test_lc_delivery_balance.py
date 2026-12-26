"""Portable examples and the optional, licensed two-copy check for #477."""
import argparse
import unittest
from tests.lc_live_highs import setUpModule  # Isolate SciPy's process-wide HiGHS scheduler.
from pathlib import Path

import numpy as np

from scripts.lc_evidence import delivery_balance as b
from scripts.lc_evidence import delivery_balance_check as check


def toy(levels=(10.,30.), dates=(1,3)):
    stock = np.array(levels)
    q = np.full(len(stock),100.)
    x = np.zeros((max(dates)+1,4))
    return b.Sample(stock,stock.copy(),q,q.copy(),x,x.copy(),np.array(dates),2).validate()


class BalanceTests(unittest.TestCase):
    def bound(self, sample, band, test, target):
        solution = b.solve(sample,'joint','free',band,test)
        other = check.check(sample,'joint','free',band,test,solution,b)
        self.assertAlmostEqual(solution['upper'],target,places=9)
        self.assertAlmostEqual(other['floor'],target,places=8)

    def test_calendar_not_row_number(self):
        self.bound(toy(), (0.,.4),'speed',.1)
        self.bound(toy(dates=(1,2)), (0.,.4),'speed',.2)
        self.bound(toy(), (0.,.4),'common',.1)

    def test_physical_minimum_matters(self):
        self.bound(toy(), (0.,.4),'free',0.)
        self.bound(toy(), (.2,.4),'free',.1)
        self.bound(toy(), (np.array([.2,.1]),np.array([.3,.2])),'free',.1)

    def test_gap_keeps_real_inflow_and_vintage(self):
        a = toy()
        a.low_flow[2,1] = 10.
        # Month 2 has no inventory observation but contributes to month 3.
        r = np.array([.8,.2]*4+[.6,.5]*4)
        np.testing.assert_allclose(a.matrix(a.low_flow)@r,[0.,5.])
        np.testing.assert_allclose(a.replay(r,a.low_flow),[0.,5.])

    def test_denominator_endpoints(self):
        a = toy((20.,20.))
        a.qlo[:] = 80.
        a.qhi[:] = 110.
        self.bound(a,(.24,.26),'common',0.)
        self.bound(a,(.26,.31),'common',.01)

    def test_ordered_ages(self):
        for move,n in [('free',14),('up',11),('down',11)]:
            points,input_rows = check.atoms('sc',move,b.route.ROUTES)
            self.assertEqual(input_rows.shape,(4,n))
            d = points[:,1]-points[:,0]
            self.assertEqual(np.max(abs(d[:,1:])),0.)
            if move!='free':
                self.assertTrue(np.all((1 if move=='down' else -1)*d<=0.))
        self.assertEqual(len(check.atoms('joint','free',b.route.ROUTES)[0]),32)

    def test_nonconstant_zero_cost_and_direction(self):
        a = toy((17.,9.,18.),(1,2,3))
        x = np.array([[25.,15.,4.,2.],[28.,9.,7.,1.],[14.,9.,5.,3.],[20.,16.,8.,2.]])
        a.low_flow[:] = x-.01
        a.high_flow[:] = x+.01
        for move in b.route.DIR:
            for mode in ['common','free','speed']:
                s = b.solve(a,'sc',move,(0.,.5),mode)
                check.check(a,'sc',move,(0.,.5),mode,s,b)

    def test_public_only(self):
        result = b.validate(b.read(b.OUT))
        self.assertEqual(result['checks'],1004)
        self.assertEqual([sum(k['zero_by_layer']) for k in result['ranges']],[60,8,0,0,0])
        self.assertEqual(sum(z['above'] for z in result['cases']),68)
        result['ranges'][1]['zero_by_scope'][0] += 1
        with self.assertRaises(ValueError):
            b.validate(result)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','a','b'):
        cli.add_argument('--'+key,type=Path,required=True)
    args = cli.parse_args()
    print(b.audit(args.study,args.a,args.b))
