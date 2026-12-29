import unittest
from itertools import product
import numpy as np
from scripts.lc_evidence import dispatch_transit_bound as b


def sample():
    x=dict(flex=np.array([[.5,.4]]),picked=np.array([[.3,.6]]),prev_physical=np.array([[.3,.3]]))
    mid=np.array([1.,1.25,.25,.30,1.5,.36])
    return x,(mid,mid-.01,mid+.01)


class Bounds(unittest.TestCase):
    def test_both_openings(self):
        x,box=sample()
        for k in b.OPEN:
            v=b.lower(x,box,k)
            b.check_vertices(x,box,k,v)
            self.assertLess(v[0,5],v[0,4])
            self.assertGreater(v[0,6],0.)

    def test_flexible_and_contract_together(self):
        x,box=sample()
        x['picked'][0,1]=x['picked'][0,0]
        v=b.lower(x,box,'model')[0]
        np.testing.assert_allclose(v[3:6],v[5])

    def test_switch_signs(self):
        x,box=sample()
        x['flex']*=4
        v=b.lower(x,box,'survey')
        self.assertEqual(v[0,6],0.)
        b.check_vertices(x,box,'survey',v)

    def test_one_interval_witness(self):
        x,box=sample()
        m=box[0]
        y=b.lower(x,(m,)*3,'model')[0]
        self.assertAlmostEqual(y[0]+y[1],y[2])
        v=b.lower(x,box,'model')[0]
        self.assertLess(v[0]+v[1],v[2])

    def test_delta_sharp_for_available_flows(self):
        for d in (0.,.3,1.):
            for a,b2 in product((1.,3.),repeat=2):
                pts=[(0.,0.),(0.,d),(1.-d,1.),(1.,1.)]
                gross=min(l*a+(1.-r)*b2 for l,r in pts)
                self.assertAlmostEqual(gross,(1.-d)*min(a,b2))

    def test_signed_mapping(self):
        self.assertEqual(b.coincident_histories({'rounded':{'0211':16,'2210':7}}),
                         {'SS':False,'ST':False,'TS':True,'TT':True})

    def test_public(self):
        self.assertEqual(len(b.verify(b.read(b.PUBLIC))),64)
