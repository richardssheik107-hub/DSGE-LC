import itertools
import unittest

import numpy as np

from scripts.lc_evidence import information_limit as info
from scripts.lc_evidence.record import read


class TestInformation(unittest.TestCase):
    def test_feasibility(self):
        for a in [-.25,.5,.89,1.]:
            r = np.array([-1.,-.5,0.,.7,.96,1.])
            cap = info.witness(r,a)
            for q,m in zip(r,cap,strict=True):
                angle = np.linspace(0,np.arccos(a),30001)
                trials = q*np.cos(angle)+np.sqrt(1-q*q)*np.sin(angle)
                self.assertAlmostEqual(m,trials.max(),places=7)
                for b in [0.,.4,.9]:
                    self.assertEqual(q>=info.floor(a,b)-1e-9,m>=b-1e-9)

    def test_rounded_lower_bound(self):
        a,b = np.array([.2,.3,-.3,.6]),np.array([-.4,.1,-.5,.2])
        x,y = np.stack([a-.012,a+.01]),np.stack([b-.008,b+.007])
        lo = info.box_min(x,y)
        self.assertGreater(lo,0.)
        for p in itertools.product(*zip(*x)):
            for q in itertools.product(*zip(*y)):
                self.assertGreaterEqual(np.corrcoef(p,q)[0,1],lo-1e-10)
        self.assertAlmostEqual(info.box_min([a,a],[b,b]),np.corrcoef(a,b)[0,1])

    def test_report(self):
        v = info.validate(read(info.OUT))
        for k in range(7):
            self.assertLessEqual(v['jointly_possible'][k],min(z['arms'][k]['possible'] for z in v['cases'].values()))
        v['cases']['all']['a'] -= .04
        with self.assertRaises(ValueError):
            info.validate(v)
