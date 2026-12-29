import unittest
import numpy as np
from scripts.lc_evidence.dispatch_industry_bond_scale import (cohort,deposit,implied,opening,
                                                             point_series)


class BondScale(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(opening('2024-12'),'2025-01')
        self.assertEqual(opening('2024-02'),'2024-03')

    def test_percent(self):
        q = deposit(12.,30)
        self.assertAlmostEqual(q[0],1./1.01)
        self.assertAlmostEqual(q[1],365/368.6)
        self.assertAlmostEqual(q[2],np.exp(-.01))

    def test_harmonic(self):
        m = np.array([.4,.55])
        inflation = np.array([.97,1.01])
        p = implied(m.sum(),(m/inflation).sum())
        self.assertTrue(-3.<p<1.)
        self.assertLess(p,100.*(m@inflation/m.sum()-1.))

    def test_outside_discrete(self):
        q = np.ones((20,8,8))
        q[0,0] = -1.
        q[1] = .25
        r = cohort(q,-.25,.25)
        self.assertEqual((r['all_high'],r['any_inside'],r['all_outside']),(18,1,19))

    def test_curve_clock(self):
        curve = dict(ycDefName='中债国债收益率曲线(即期)',
                     ycDefId='2c9081e50a2f9606010a3068cae700010.083333',
                     seriesData=[[1723564800000,2.]])
        self.assertEqual(point_series([curve]),{'2024-08-14':2.})

    def test_delayed_history_weight(self):
        z = cohort([np.ones((8,8))]*19+[np.zeros((64,8))],-.1,.1)
        self.assertEqual(z['inside'],512)
        self.assertAlmostEqual(z['equal'][2],.05)
