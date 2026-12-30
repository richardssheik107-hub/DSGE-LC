import copy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_formula_rebase as r


class TestRebase(unittest.TestCase):
    def test_equal_terms(self):
        x = np.array([1.,np.nextafter(1.,2.),2.])
        z = r.log_mean(x,np.ones(3))
        np.testing.assert_allclose(z,[1.,1.,1./np.log(2.)])
        np.testing.assert_array_equal(z,r.log_mean(np.ones(3),x))
        with self.assertRaises(ValueError):
            r.log_mean(-x,x)

    @staticmethod
    def data(f,l,p,g,w,n,y,revenue):
        return {k:np.atleast_1d(v) for k,v in
                dict(ds=f,picked=l,spot=p,flex_price=p+g,w=w,nd=n,yb=y,pb=revenue/y).items()}

    def test_pure_reference(self):
        old = self.data(.6,.4,1.,0.,1.,2.4,1.,4.)
        new = self.data(.6,.4,1.,0.,1.,.8,.5,2.)
        parts,bridge,err = r.split(old,new,(.6,.4,2.4,1.,.8,.5))
        self.assertLess(err,1.e-14)
        for k,row in parts.items():
            self.assertAlmostEqual(row[0],.25 if k=='reference' else 0.)
        self.assertAlmostEqual(bridge['old_labor'][0],.25)
        self.assertAlmostEqual(bridge['new_labor'][0],.5)

    def test_finite_movements(self):
        old = self.data(.6,.4,1.,0.,1.,2.4,1.,4.)
        n = .8*2.**1.25
        revenue = 2.*1.7+1.3*n/.8
        new = self.data(1.2,.8,1.5,.2,1.3,n,1.,revenue)
        norm = (.6,.4,2.4,1.,.8,.5)
        parts,_,_ = r.split(old,new,norm)
        self.assertAlmostEqual(sum(parts.values())[0],3./revenue-.25)
        self.assertAlmostEqual(parts['surcharge'][0],-.25*3./revenue*.2/1.5)
        self.assertTrue(parts['quantity'][0]<0 and parts['spot'][0]>0 and parts['wage'][0]<0)
        new['pb'] *= 1.1
        with self.assertRaises(ValueError):
            r.split(old,new,norm)

    def test_matched_parents(self):
        previous = np.array([.2,-.1])
        net = np.repeat([.01,-.02],8)
        old = dict(q=np.ones(16),gate_out=np.ones(16),plant_stock=np.ones(16))
        new = dict(old,q=1.+net,plant_stock=1.+.99*np.repeat(previous,8)+net)
        _,record = r.net_flow(old,new,previous,.99)
        self.assertEqual((record['positive'],record['negative']),(8,8))
        with self.assertRaises(ValueError):
            r.net_flow(old,new,previous[::-1],.99)
        with self.assertRaises(ValueError):
            r.net_flow(old,new,None,.99)

    def test_public(self):
        z = r.read(r.PUBLIC)
        r.verify(z)
        altered = copy.deepcopy(z)
        altered['cases']['2025-10']['levels'][3]['net']['positive'] = 0
        altered['receipts'] = {e:r.canonical(altered['cases']) for e in 'AB'}
        with self.assertRaises(ValueError):
            r.verify(altered)
