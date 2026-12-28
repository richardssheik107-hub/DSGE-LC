import unittest
import numpy as np
from scripts.lc_evidence import dispatch_storage_prices as cap
from tests.test_lc_dispatch_storage_verify import fixture


class StorageCertifiedPath(unittest.TestCase):
    def test_price_shift_retests_old_stock_only_at_its_own_price(self):
        m,rows,old=fixture(3)
        m.loss=m.p.inventory_survival
        self.assertLess(cap.path.verifier.verify(m,rows,old)['error'],1.e-12)
        new=[rows[0],*(dict(z,spot=1.05*z['spot']) for z in rows[1:])]
        after,_=cap.path.block.solve(m,new,old[0]+.04)
        self.assertGreater(cap.path.verifier.verify(m,new,after)['error'],1.e-5)
        self.assertLess(cap.corner(m,new,after)['error'],1.e-12)
        self.assertGreater(cap.corner(m,new,old)['error'],1.e-5)

    def test_exact_price_order_unequal_children_and_urgency(self):
        m,rows,old=fixture(3)
        m.loss=m.p.inventory_survival
        m.share=.54
        m.u=.4
        slack,margin,pivot=cap.envelope.bounds(m,rows)
        self.assertGreater(min(margin,pivot),0.)
        p,q=rows[0]['spot'],rows[0]['q']
        def experiment(ratio,delta):
            z=[rows[0],*(dict(r,spot=r['spot']*x) for r,x in zip(rows[1:],ratio,strict=True))]
            v,_=cap.path.block.solve(m,z,old[0]+delta)
            return cap.path.raw(m,z,v[0],v[1],p,q)[0]
        lower=experiment([1.2]*3,.05)-slack
        rng=np.random.default_rng(22)
        for _ in range(12):
            prices=[rng.uniform(.3,1.2,len(r['inv'])) for r in rows[1:]]
            self.assertTrue((experiment(prices,.07)>=lower).all())

    def test_price_and_quantity_scales(self):
        v=np.array([.3,.4])
        g=np.array([.07,-.03])
        eps=np.full(2,1.e-8)
        k=np.array([2.,1.])
        np.testing.assert_allclose(cap.path.lower(v,g,eps,k),[.334999995,0.])
        with self.assertRaises(ValueError):
            cap.path.lower(v,g,eps,k*0)

    def test_invalid_neighbor_slope_or_insufficient_displacement(self):
        m,rows,old=fixture()
        m.loss=m.p.inventory_survival
        with self.assertRaises(ValueError):
            cap.path.maximum_principle(m,old[0]*0.)
        m.u=1.e4
        with self.assertRaises(ValueError):
            cap.path.maximum_principle(m,old[0])
