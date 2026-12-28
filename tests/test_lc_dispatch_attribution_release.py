import unittest
import numpy as np
from scripts.lc_evidence import dispatch_attribution_release as a, dispatch_route_scale as w
from scripts.lc_evidence import dispatch_service_release as s


class Comparisons(unittest.TestCase):
    def test_pairs(self):
        x=np.arange(1.,8.)
        y=np.column_stack([x,-x])
        row=a.influence(x,y,[np.column_stack((x,2*x)),np.column_stack((x,-x,x))])
        self.assertEqual(row['drop2']['positive'],[21,0])
        self.assertEqual(row['drop1']['plan']['majority'],0)
        r=a.split(x,x,x>3)
        self.assertAlmostEqual(r['total'],4.)
        self.assertAlmostEqual(r['across'],3.)

    def test_weights_and_growth(self):
        p=np.array([[1.,2.,3.],[2.,2.,2.]])
        q=np.array([[2.,1.,3.],[3.,3.,3.]])
        weights,g=w.weights(p,q)
        np.testing.assert_allclose((weights*g).sum(1),[0.,np.log(1.5)])
        a,b,_=w.components(dict(start=p,end=q),weights[0],g[0])
        np.testing.assert_allclose(a+b,(weights*g).mean(0)-weights[0]*g[0])

    def test_storage_bounds(self):
        y=np.ones((1,8))
        u=np.ones(1)
        m=dict(index=.1*y,unit=.25*u,original=.3*u,weight=y/8)
        z=dict(charge=.3*u,free_next=.4*y,discount=.12*y)
        step=lambda f:s.adjustments(z,m,u*.3,f)
        np.testing.assert_allclose(step(z['free_next']),0.,atol=1.e-14)
        self.assertTrue((step(.5*y)>.5*(step(y)+step(0.*y))).all())
