import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import scale_cost as sc, scale_paths as sp


class TestScale(unittest.TestCase):
    def test_known_sequence(self):
        # A prior generic LP initializes the process-level HiGHS scheduler.
        self.assertTrue(linprog([.1],method='highs').success)
        z=[-.03]
        for sign in [1,1,1,-1,-1,-1,1,-1,1]:
            z.append(.75*z[-1]+.01*sign)
        y=np.array(z)+7.
        y[5:7]=np.nan
        r,seq=sc.envelope(y,np.ones(10),'fixed_full',binary=True)
        self.assertAlmostEqual(r['floor'],0.)
        self.assertAlmostEqual(r['ceiling'],0.)
        self.assertEqual(len(seq),10)
        self.assertFalse(seq[5]['included'])
        self.assertIn(seq[5]['sign'],[-1.,1.])

    def test_shift_and_range(self):
        y=np.array([0.,.5,.4,0.,.6,-.6,.3])
        a,_=sc.envelope(y,y,'fixed_full')
        b,_=sc.envelope(y+6,y-7,'fixed_full')
        self.assertAlmostEqual(a['floor'],b['floor'])
        self.assertGreaterEqual(a['floor'],.56-1e-8)

    def test_lag_selection(self):
        p=np.array([.2,.3,-.1,.05,.7,.8,.4,.2,.0])
        y=1.5+np.roll(p,3)*.7
        z,_=sc.envelope(y,p,'spot_mix')
        self.assertLess(z['floor'],1e-8)
        self.assertEqual(z['n'],6)

    def test_gap(self):
        mask=np.array([True,True,False,True,True,True])
        data=np.array([[.1,.5,1.,.2,.6,-.4]])
        a=sp.statistics(data,mask)
        corr=np.corrcoef([.1,.2,.6],[.5,.6,-.4])[0,1]
        self.assertAlmostEqual(a['acf1'][0],corr)

    def test_cost_receipt(self):
        info=sc.validate(sc.read(sc.OUT))
        self.assertEqual(info['bounds'][0]['outside'],23)
        self.assertTrue(all(x['solved'] for x in info['summary']))
