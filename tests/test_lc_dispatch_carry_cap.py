import unittest
from warnings import catch_warnings,filterwarnings
import numpy as np
from scipy.optimize import OptimizeWarning
from scripts.lc_evidence import dispatch_carry_cap as m


def example():
    return dict(Q0=1.,P0=1.,free=.2,free0=.1,a=.99,share=.25,u=2.,k=3.,mass=.97,
                w=np.ones(8)/8,volume=.1,position=-.1,tol=1.e-8,interval=0.,wedge=-.02,
                gtol=1.e-8,pref=1.,itol=1.e-8,qref=1.,storage_linear=.02,
                storage_quadratic=.5,reserve=.1,batch2=.4*np.ones(8),reserve2=.1*np.ones(8),
                Q2=np.ones(8),flex2=.5*np.ones(8),S0=.3,S=.4,S2=.45*np.ones(8))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # HiGHS has one process-wide worker pool, even across test modules.
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset=getattr(_Highs,'resetGlobalScheduler',None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset,True)

    def test_paired_planes_match_direct_formula(self):
        z=example()
        truth=np.array([[.12,0.,0.,-.05],[0.,0.,0.,0.]])
        t=4
        for i in (.03,.24):
            for premium in (-.08,.12):
                truth[0,3]=premium
                b=m.supports(z,truth,t)
                a=z['a']
                q=np.linspace(.95,1.15,8)
                x=np.r_[1.,i-.2,.02,.2,.2,1.2,q,1.]
                f=np.zeros(8)
                f[t]=.5-1.+.99*(i-.2)+q[t]-.02
                u=2.*max(.25*(1.2-.1-i)-.75*a*.1,0.)
                price=min((1-a*.97*np.exp(premium+.01))*np.exp(p) for p in (.11,.13))
                local=price+.02+.5*i+3*(i-.1)-.25*u-(1.+a*.97)*1.e-8
                def direct(flow):
                    inv=a*i+q-.4-flow
                    U=2.*np.maximum(.25*(flow+.3)-a*i,0.)
                    return local-.97*np.mean(a*.75*U+3*(inv-i))
                self.assertAlmostEqual(min(np.dot(b['one'],x)),direct(f))
                self.assertAlmostEqual(min(np.dot(b['zero'],x)),direct(np.zeros(8)))
                self.assertAlmostEqual(b['near']@x,i-1.e-8)

    def test_positive_stock_only(self):
        z=example()
        z['position']=z['volume']-z['tol']/2
        with self.assertRaises(ValueError):
            m.supports(z,np.zeros((2,4)),0)

    def test_service_coefficient(self):
        z=example()
        z['k']=.01
        with self.assertRaises(ValueError):
            m.supports(z,np.zeros((2,4)),0)

    def test_same_witness(self):
        # -1 <= u <= 1. The second constraint requires u <= -.5,
        # and the first requires u >= .5. They cannot both hold.
        u,c=np.eye(15)[[0,-1]]
        rows=np.stack((u-c,-u-c))
        planes=dict(near=c,zero=[u-c],one=[.5*c-u],slope=1.,original=1.5,unit=1.)
        with catch_warnings():
            filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
            self.assertEqual(m.screen(rows,planes)['code'],2)
            planes['original']=.5
            self.assertEqual(m.screen(rows,planes)['code'],3)

    def test_both_stock_ratios(self):
        z=example()
        x=np.r_[1.,0.,0.,.1,.2,1.,np.ones(8),1.]
        truth=np.array([[0.,0.,np.log(.4/.3),0.],[0.,0.,np.log(.45/.4),0.]])
        b=m.box_rows(z,truth,0)
        self.assertLessEqual((b@x).max(),1.e-14)
        x[2]=.02
        self.assertGreater((b@x).max(),.01)

    def test_near_face_waives_only_upper_euler(self):
        rows=np.array([[1.,-1.],[-1.,-1.]])
        with catch_warnings():
            filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
            self.assertTrue(m.screen(rows,dict(near=np.array([1.,1.])))['near'])
            failed=np.array([[1.,1.],[-1.,1.]])
            self.assertEqual(m.screen(failed,{})['code'],0)
