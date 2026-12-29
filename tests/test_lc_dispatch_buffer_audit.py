"""Small #772 checks. No stored controls or additional equilibrium solutions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_buffer_audit as audit


def fixture():
    p = SimpleNamespace(storage_linear=.02,storage_quadratic=.05,inventory_survival=.99,
                        alpha_s=.2,gamma=(1.,1.1,2.,1.4),beta=.9)
    m = SimpleNamespace(c0=SimpleNamespace(flexible=.5),p=p,qref=2.,pref=.5,flex_k=.4)
    def node(shape):
        f = np.full(shape,.75)
        use = np.full(shape,.63)
        price = np.full(shape,1.1)
        return dict(ds=f,buyer_use=use,buyer_stock=np.zeros(shape),
                    flex_price=price,spot=np.ones(shape),pb=np.ones(shape),
                    yb=price*use/p.alpha_s,consumption=np.ones((*shape,4)))
    z, f = node((2,)), node((2,16))
    return m,z,f,np.full((2,16,3),p.beta/16.)


def set_quote(m,f,price):
    f['spot'][:] = price-.1
    f['flex_price'][:] = price
    f['yb'][:] = f['flex_price']*f['buyer_use']/m.p.alpha_s


class BufferAuditTests(unittest.TestCase):
    def test_zero_and_positive_stock_corners(self):
        m,z,f,M = fixture()
        z['buyer_stock'][1] = .12
        quote = (1.1+.02+.05*.12)/(.99*.9)
        set_quote(m,f,np.array([[1.1],[quote]]))
        raw,scaled,gap,errors = audit.buyer(m,z,f,M)
        np.testing.assert_allclose(gap,[1.12-.99*.9*1.1,0.],atol=1.e-14)
        self.assertLess(max(abs(raw).max(),abs(scaled).max(),*errors.values()),1.e-13)
        z['buyer_stock'][0] = .1
        raw,scaled,_,errors = audit.buyer(m,z,f,M)
        self.assertAlmostEqual(raw[0],.1)
        self.assertAlmostEqual(scaled[0],.05)
        self.assertGreater(errors['buyer_complement'],0.)

    def test_unprofitable_zero_rejected_when_marginal_saving_increases(self):
        m,z,f,M = fixture()
        f['consumption'][0,:,2] = .8
        M[0,:,1] /= .8**2
        raw,scaled,gap,errors = audit.buyer(m,z,f,M)
        self.assertAlmostEqual(gap[0],1.12-.99*1.1*.9/.8**2)
        self.assertLess(raw[0],0.)
        self.assertAlmostEqual(scaled[0],gap[0]/m.pref)
        self.assertGreater(errors['buyer_complement_scaled'],0.)
        self.assertLess(errors['buyer_kernel'],1.e-14)
        self.assertAlmostEqual(raw[1],0.)

    def test_twin_kernel_and_price_are_checked_before_compression(self):
        m,z,f,M = fixture()
        f['spot'][1,0] += .01
        M[0,0,1] += .002
        errors = audit.buyer(m,z,f,M)[3]
        self.assertGreater(errors['buyer_kernel'],1.e-4)
        self.assertGreater(errors['buyer_twins'],1.e-4)
        self.assertGreater(errors['dispatch_flex'],1.e-4)

    def test_use_not_receipts_pins_marginal_technology(self):
        m,z,f,M = fixture()
        self.assertLess(audit.buyer(m,z,f,M)[3]['dispatch_flex'],1.e-13)
        z['yb'] = z['ds']*z['flex_price']/m.p.alpha_s
        self.assertGreater(audit.buyer(m,z,f,M)[3]['dispatch_flex'],.1)
        for name in ('ds','buyer_use'):
            m,z,f,M = fixture()
            f[name][0,4] = 0.
            with self.assertRaisesRegex(ValueError,'Positive purchases'):
                audit.buyer(m,z,f,M)

    def test_both_signed_starts_and_contingent_stock_corruption(self):
        p = SimpleNamespace(shock_scales=(.1,.1,.1,.012),shock_persistence=(.9,.9,.9,.8))
        t = SimpleNamespace(m=SimpleNamespace(p=p))
        def opening(tree,key,sign):
            r = np.zeros(28)
            r[3] = .012 if sign%2 else -.012
            return r
        key = dict(sign=7)
        saved = t.s = opening(t,key,7)
        def states(tree,controls):
            result = []
            for j,layer in enumerate(controls):
                x = np.tile(tree.s,(len(layer),1))
                x[:,3] *= .8**j
                if j:
                    x[:,27] = np.repeat(controls[j-1][:,32],8)
                result.append(x)
            return result
        def verdict(tree,X,V,key,sign):
            np.testing.assert_array_equal(X[0][0],opening(tree,key,sign))
            return dict(sign=sign)
        V = [np.zeros((8**j,33)) for j in range(5)]
        V[1][1,32] = .03
        X = states(t,V)
        with patch.object(audit,'_layout'), patch.object(audit,'_opening',side_effect=opening), \
             patch.object(audit.old.arrival.b,'states',side_effect=states), \
             patch.object(audit,'_sign',side_effect=verdict):
            rows = audit.verify(t,X,V,key)
            self.assertEqual([r['sign'] for r in rows],[7,6])
            self.assertIs(t.s,saved)
            X[2][8,27] *= .99
            with self.assertRaises((ValueError,AssertionError)):
                audit.verify(t,X,V,key)
            self.assertIs(t.s,saved)
            X[0][0,27] = 1.e-4
            with self.assertRaisesRegex(ValueError,'empty buyer opening'):
                audit.verify(t,X,V,key)
            self.assertIs(t.s,saved)

    def test_original_physical_and_financial_thresholds(self):
        for key in ('buyer_link','paid_carry','transition_plan','shock_all','buyer_twins'):
            self.assertEqual(audit.ck.threshold(audit.ALIASES[key]),1.e-11)
        for key in ('inherited','transfer','clearing','leaf_holdings'):
            self.assertEqual(audit.ck.threshold(key),1.e-12)
        for key in ('raw','scaled','buyer_complement','buyer_complement_scaled'):
            self.assertEqual(audit.ck.threshold(key),1.e-8)


if __name__ == '__main__':
    unittest.main()
