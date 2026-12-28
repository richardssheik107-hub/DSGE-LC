import unittest
from types import SimpleNamespace
import numpy as np
from scripts.lc_evidence import live_tree, dispatch_intent_parts as parts


class Intention(unittest.TestCase):
    def setUp(self):
        self.p=SimpleNamespace(beta=.96,gamma=(1.,1.))
        c=np.tile([1.,2.],4)
        y=np.tile([1.,3.],4)

        def row(q,prod,plan):
            u=np.ones(8)
            return dict(q=q*u,producer=prod*u,planned=plan*u,spot=q*u+1.,plant_stock=u,
                        forward=3.*u,q_sc=.4*q*u,q_mica=.3*q*u,q_salt=.3*q*u,defer=u*0.)
        d=row(2.,1.,5./3.)
        a=row(2.,1.,2.)
        self.data=dict(D=(d,row(y,c,2.)),S=(d,row(2.*y,c,2.)),A=(a,row(y,1.,2.)),A0=(a,row(.5*y,1.,2.)))

    def test_normalisation_and_news(self):
        z=parts.compute(self.p,self.data)
        np.testing.assert_allclose(z['D']['quantity']['tilt'],np.log(1.2))
        for arm,scale in zip(('D','S','A','A0'),(1.,2.,1.,.5),strict=True):
            x=z[arm]
            self.assertLess(x['worst'],1.e-12)
            np.testing.assert_allclose(x['quantity']['rule'],np.log(scale))
            np.testing.assert_allclose(x['route']['q_sc'],.4*x['market'][:,1])

    def test_wrong_discount(self):
        self.data['D'][0]['planned'][:]=2.
        with self.assertRaisesRegex(ValueError,'Euler'):
            parts.compute(self.p,self.data)

    def test_wrong_parent(self):
        self.data['S']=(self.data['A'][0],self.data['S'][1])
        with self.assertRaises(AssertionError):
            parts.compute(self.p,self.data)
