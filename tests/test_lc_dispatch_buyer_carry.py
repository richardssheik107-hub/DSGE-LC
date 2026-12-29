import unittest
from types import SimpleNamespace
import numpy as np
from scripts.lc_evidence import dispatch_buyer_carry as b


def fixture(output,focus):
    q=np.array(output)
    v=np.array([1.,q[0],.3,.3,q[1],.3])
    s=np.full((1,2),.3)
    x=dict(q=q[None,:],prev_physical=s,physical=s,free=.5*s,batch=.4+0*s,
           picked=.4+0*s,flex=.597+0*s)
    return b.paired(x,(v,)*3,focus)['center']


class CarryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Other tests can leave HiGHS' process-wide worker pool at its default size.
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset=getattr(_Highs,'resetGlobalScheduler',None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset,True)

    def test_seller_and_consumer(self):
        self.assertEqual(fixture((1.05,.98),(1,-1,1))['joint'],1)
        z=fixture((1.05,.98),(1,1,1))
        self.assertEqual(z['joint'],0)
        self.assertAlmostEqual(z['lower'],.02-.98*.01-.01*.01*1.05)

    def test_net_also_binds(self):
        self.assertEqual(fixture((1.05,.98),(1,-1,0))['joint'],1)
        self.assertEqual(fixture((1.05,.98),(1,-1,-1))['joint'],0)

    def test_unfunded_batch(self):
        self.assertEqual(fixture((.35,1.),(0,0,0)),{'seller':0,'joint':0,'lower':None})

    def test_model_derivative(self):
        p=SimpleNamespace(beta=.98,gamma=[1.,1.,2.],alpha_s=.4,
                          inventory_survival=.99,storage_linear=.02)
        m=SimpleNamespace(p=p,flex_k=.5,c0=SimpleNamespace(flexible=1.),loss=.99,
                          charge_store=.02,u=.5,pickup_r=.09375)
        def state(price,flow,c):
            w=price+.5*np.maximum(0.,flow-1.)
            return dict(spot=price,ds=flow,consumption=np.repeat(c[:,None],4,axis=1),
                        flex_price=w,pb=w, yb=flow/.4)
        z=state(np.array([1.]),np.array([.75]),np.array([2.]))
        rates=np.tile([1.,2.],8)
        up=state(rates,np.tile([1.2,.7],8),rates)
        val=b.value(SimpleNamespace(m=m),z,up,16)
        # Non-normalized stochastic discount factors, not a mean price ratio.
        mu=.98*(4.*1.1+2.)/2.
        np.testing.assert_allclose(val[0,:2],[.99*mu-1.-.02,mu-1.])
        up['ds'][0]=0.
        with self.assertRaises((AssertionError,ValueError)):
            b.value(SimpleNamespace(m=m),z,up,16)
