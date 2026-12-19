import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import carry_gap as c


class TestCarryGap(unittest.TestCase):
    def test_discount_loss_split(self):
        P=np.array([.51,.67,1.])
        F=np.array([.53,.55,1.2])
        q=np.array([.97,.99,1.01])
        a,s=.91,.016
        d=c.parts(P,F,q,a,s)
        np.testing.assert_allclose(P*sum(d.values()),P+s-a*q*F)
        np.testing.assert_allclose(P*d['loss'],((1-a)*F+(1-a)*q*F)/2)
        np.testing.assert_allclose(P*d['funding'],((1-q)*F+(1-q)*a*F)/2)

    def test_boundary_and_reversal(self):
        self.assertEqual(len(set(c.CASES)),8)
        a,q,s=.99,.98,.02
        critical=(1+s)/(a*q)
        v=np.array([critical-.01,critical,critical+.01])
        margin=c.screen(1,v,q,a,s,c.CASES[0])
        np.testing.assert_allclose(margin,a*q*np.array([.01,0.,-.01]),atol=1e-15)
        np.testing.assert_allclose(c.screen(1,v,q,a,s,'funding'),1-q*v)
        np.testing.assert_allclose(c.screen(1,v,q,a,s,'none'),1-v)

    def test_consumption_units(self):
        levels=np.array([.002,.1,.2])
        d=np.array([.00001,.0002,-.00001])
        np.testing.assert_allclose(c.utility_change(levels,d,2),d/(1+d/levels))
        np.testing.assert_allclose(c.utility_change(levels,d,1),levels*np.log((levels+d)/levels))
        with self.assertRaises(ValueError):
            c.utility_change(levels,-levels,2)

    def test_published_coverage(self):
        receipt=c.read(c.OUT)
        z=c.validate(receipt)
        self.assertEqual(z['pooled']['n'],253593)
        self.assertEqual(z['groups']['random']['n'],2048*69)
        self.assertGreater(z['pooled']['frictions']['none']['below'],0)
        self.assertGreater(z['pooled']['statistics']['free_bound']['min'],c.EPS)
        self.assertGreater(z['pooled']['statistics']['critical_survival_without_fee']['min'],1)
        broken=deepcopy(receipt)
        broken['summary']['groups']['random']['statistics']['raw']['min']=0
        with self.assertRaises(ValueError):
            c.validate(broken)
