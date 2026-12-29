import unittest
import numpy as np

from scripts.lc_evidence import dispatch_recipe_numeraire as n, dispatch_recipe_units as u


class PriceNormalizationTests(unittest.TestCase):
    def test_verify(self):
        z=n.read(n.PUBLIC)
        n.verify(z)
        with self.assertRaises(ValueError):
            n.verify(dict(z,stamp=''))

    def test_section(self):
        lines=[np.array([[-1.,1.],[0.,1.],[0.,0.],[1.,0.],[1.,-3.]]),
               np.array([[1.,-1.],[-2.,-2.],[0.,0.],[1.,-3.],[-4.,1.]])]
        a=n.section(lines)
        np.testing.assert_allclose(a[[0,2,4]],[[.5,.5],[0.,1.],[.25,.8]])
        self.assertEqual(n.positive(a).tolist(),[True,False,True,False,True])

    def test_interior(self):
        rng=np.random.default_rng(927)
        a,b=rng.normal(size=(2,150,2))
        r=n.section([a,b])
        for t in np.linspace(.001,.999,41):
            direct=((a[:,0]*(1.-t)+a[:,1]*t)<=0.)&((b[:,0]*(1.-t)+b[:,1]*t)<=0.)
            np.testing.assert_array_equal(direct,(r[:,0]<=t)&(t<=r[:,1]))

    def test_coefficients(self):
        f,l,p,k,h=[np.array(a,dtype=float) for a in
                   ([0.,1.,2.],[1.,1.,.5],[2.,3.,4.],[.3,.5,.7],[1.,1.,1.])]
        z=n.line(f,l,p,k,h)
        for t in (.2,.5,.7):
            price=t/(1-t)*p+k*np.maximum(f-h,0.)
            np.testing.assert_allclose(z@np.array([1.-t,t]),
                (1.-t)*price*f**(15./16.)*l**(-1./24.))

    def test_relaxation(self):
        a=np.array([[0.,.2],[.5,.6],[.8,1.]])
        b=np.array([[.3,.4],[.7,.72]])
        self.assertEqual(n.by_group([a,b])['intervals'],[])
        self.assertEqual(n.by_group([a,b])['positive'],2)
        c=u.image(a,np.full(3,2.))
        self.assertEqual(c[0].tolist(),[0.,.5])
        self.assertTrue(np.isinf(c[-1,1]))

    def test_scale_ratio(self):
        x=[np.array([[0.,.1],[.2,.25]]),np.array([[2.,4.],[3.,np.inf]])]
        self.assertEqual(u.limits(x),8.)
