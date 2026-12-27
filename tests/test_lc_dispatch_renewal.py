import unittest
import numpy as np
from scripts.lc_evidence import dispatch_renewal as m


class RenewalTest(unittest.TestCase):
    def test_covariance(self):
        sdf=np.arange(1.,17.)/10.
        payoff=np.linspace(7,9,16)
        old=m.moments(sdf,payoff)
        new=m.moments(sdf[::-1],payoff)
        parts=m.split(old,new)
        self.assertAlmostEqual(parts['payoff'],0.)
        self.assertAlmostEqual(parts['discount'],0.)
        self.assertAlmostEqual(parts['covariance'],(sdf-sdf[::-1])@payoff/16)

    def test_quantity_and_discount(self):
        a=m.moments(np.ones(16),np.full(16,3.))
        b=m.moments(np.full(16,2.),np.full(16,4.))
        self.assertEqual(m.split(a,b),dict(discount=-3.5,payoff=-1.5,covariance=0.))
        self.assertEqual(m.split(b,a),{k:-v for k,v in m.split(a,b).items()})

    def test_invalid(self):
        for fail in (np.ones(8),np.zeros(16),np.full(16,np.nan)):
            with self.assertRaises(ValueError):
                m.moments(fail,np.ones(16))

    def test_projection(self):
        a=dict(local=1.,m=1.,y=1.,cov=0.,gradient=0.,price_part=1.,rush=0.,adjustment=0.,
               expected=1.,risk=[0.]*3,quote=0.,interior=True,positive_stock=True)
        b=dict(a,y=2.,gradient=-1.,price_part=2.,expected=2.,quote=1.1,risk=[.1,.1,.1])
        item=m.decompose(a,b)
        self.assertAlmostEqual(item['risk_projection'],.1)
        self.assertEqual(m.summarize([item])['common_larger'],1)
        with self.assertRaises(ValueError):
            m.decompose(a,dict(b,quote=1.2))
        with self.assertRaises(AssertionError):
            m.decompose(a,dict(b,rush=.1))
