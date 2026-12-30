"""Test the economic outer bound without loading a commercial series."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import dispatch_marginal_rights as z


class MarginalTests(unittest.TestCase):
    def example(self,r0,parts=z.PARTS):
        R,o,Q,c=0.4,0.3,0.18,1.5
        return z.permission(r0,z.m.boundary(R,o,Q,c),R,o,Q,c,parts)

    def test_enclosure(self):
        coarse=self.example(2.,32768)
        fine=self.example(2.)
        self.assertLessEqual(coarse['low'],fine['low'])
        self.assertGreaterEqual(coarse['high'],fine['high'])
        self.assertLessEqual(fine['low'],fine['direct']+1.e-12)
        self.assertLess(fine['direct'],fine['high'])
        self.assertGreater(fine['low'],self.example(5.)['high'])

    def test_no_premium(self):
        with self.assertRaises(ValueError):
            self.example(1.)

    def test_bound_is_not_average_mix(self):
        r0=3.
        v=self.example(r0)
        s=v['p']
        h=z.m.boundary(.4,.3,.18,1.5)
        g=z.m.boundary(.4*s,.3,.18,1.5)
        r=r0*s**(-4)*(z.m.technology(h)/z.m.technology(g))**10
        self.assertAlmostEqual(s*(1.+v['direct']*(r-1.)),1.)
        self.assertGreater(1./(1.+1.5*r),v['high'])

    def test_sealed(self):
        data=z.read(z.PUBLIC)
        self.assertTrue(z.verify(data))
        for key in ('direct','high','n'):
            r=deepcopy(data)
            r['carry']['steel_allowance']['original'][key]=0
            r['seal']=z.seal({k:v for k,v in r.items() if k!='seal'})
            with self.assertRaises(ValueError):
                z.verify(r)
        r=deepcopy(data)
        r['instant']['common_linked'].append('2024-08')
        r['seal']=z.seal({k:v for k,v in r.items() if k!='seal'})
        with self.assertRaises(ValueError):
            z.verify(r)
