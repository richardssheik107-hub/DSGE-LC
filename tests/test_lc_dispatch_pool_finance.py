import unittest

import numpy as np

from scripts.lc_evidence import dispatch_pool_price as release


f = release.f


def example(k=1.,a=0.,residual=0.):
    y = np.linspace(.4,1.6,16)[None,:]*np.array([[1.2],[.5]])*k
    price = np.array([1.3,.6])
    w = np.tile(1.+np.linspace(-a,a,16),(2,1))/16.
    q = np.sum(y*w,axis=1)
    return f.rates(price,q+residual,y,w)


class PairedPricing(unittest.TestCase):
    def test_cross_pure_physical(self):
        a,b = example(),example(1.1)
        c,d = f.cross(a,b)
        self.assertTrue((a['jensen']>0.).all())
        np.testing.assert_allclose(c[:,1],np.log(1.1))
        np.testing.assert_allclose(c[:,2:],0.,atol=1.e-13)
        np.testing.assert_allclose(d[:,1],c[:,1])

    def test_prices_constant(self):
        a,b = example(),example(a=.4)
        x,y = f.cross(a,b)
        np.testing.assert_allclose(x[:,1],0.,atol=1.e-13)
        np.testing.assert_allclose(x[:,2],b['b']-a['b'])
        np.testing.assert_allclose(y[:,3],x[:,2])
        np.testing.assert_allclose(y[:,:3],0.,atol=1.e-13)

    def test_position_wedge(self):
        d,p = example(),example(residual=.05)
        x,_ = f.cross(d,p)
        np.testing.assert_allclose(x[:,3],p['b']-d['b'])
        self.assertTrue((x[:,3]>0.).all())

    def test_changes_reverse(self):
        a,b = example(),example(.85,.7,.001)
        for x,y in zip(f.cross(a,b),f.cross(b,a),strict=True):
            np.testing.assert_allclose(x,-y,atol=1.e-13)
            u,v = f.contributions(a,b,-.001,x)
            self.assertAlmostEqual(u.sum(),(b['b'].mean()+.001)**2-(a['b'].mean()+.001)**2)
            self.assertAlmostEqual(v.sum(),np.mean((b['b']+.001)**2-(a['b']+.001)**2))

    def test_direction(self):
        np.testing.assert_array_equal(f.position(np.array([-2.,.2,2.]),2.),[-1,0,1])
        with self.assertRaises(ValueError):
            f.position(np.array([2.0001]),2.)
        with self.assertRaises(ValueError):
            example(a=1.01)


if __name__=='__main__':
    unittest.main()
