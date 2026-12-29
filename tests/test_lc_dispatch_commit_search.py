import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_search as run
from tests.test_lc_dispatch_commit_check import example


def simple():
    z = example()
    z.update(advance=1.11,E18=0.,E181=np.zeros(8),E05=0.,E051=np.zeros(8),
             E20=0.,E201=np.zeros(8),free_prev1=np.full(8,z['free']))
    for suffix in ('1','2'):
        z['point'+suffix] = z['P'+suffix]+z['tau']*z['charge'+suffix]
    rng = np.random.default_rng(792)
    m = {}
    for name,size in [('f1',(8,)),('f2',(8,8)),('v1',(8,)),('v2',(8,8))]:
        p = rng.normal(0.,.05,size=(int(np.prod(size)),92))
        p[:,-1] = .5/z['Q'] if name[0]=='f' else 0.
        m[name] = p.reshape(*size,92)
    return z,m


class TestSearch(unittest.TestCase):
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


    def test_lower(self):
        z,m = simple()
        self.assertGreater(run.theory.lower_bound(z).min(),0.)
        z['P1'][0] = 100.
        with self.assertRaises(ValueError):
            run.theory.coefficients(z,dict(system=m))

    def test_tangent(self):
        z,m = simple()
        c = run.theory.coefficients(z,dict(system=m))
        x = c['e']
        self.assertLess(np.max(abs(run.theory.margins(c,x))),1.e-12)
        for a in (.01,.5):
            h = np.r_[np.cos(np.arange(91)),0.]
            w = x+a*h
            t = run.theory.margins(c,w,True)
            np.testing.assert_allclose(t@w,run.theory.margins(c,w),atol=1.e-12)
            d = (run.theory.margins(c,w+1.e-6*h)-run.theory.margins(c,w-1.e-6*h))/2.e-6
            np.testing.assert_allclose(t@h,d,atol=1.e-8)

    def test_child_cashflow(self):
        z,m = simple()
        c = run.theory.coefficients(z,dict(system=m))
        x = np.r_[.1*np.cos(np.arange(91)),1.]
        f,g = (z['Q']*(m[key]@x) for key in ('f1','f2'))
        i = z['free1']+z['Q']*(m['v1']@x)
        a = run.theory.child.direct(z,f,g,i)
        np.testing.assert_allclose(a,run.theory.margins(c,x)[10:],atol=1.e-12)

    def test_positive(self):
        for edition in 'AB':
            r = np.array([[-1.,0.],[1.,-1.]])
            f = np.array([[1.,0.],[-1.,1.]])
            val,w,y,stats = run.maximin(r,f,edition)
            self.assertAlmostEqual(val,.5)
            self.assertAlmostEqual(w[0],.5)
            self.assertGreaterEqual(y.min(),0.)

    def test_minimax(self):
        r = np.array([[-1.,0.],[1.,-1.]])
        j = np.array([[1.,-.3]])
        x = np.array([.7,1.])
        self.assertAlmostEqual(run.step(x,r,j,.8)[0],-.4)
        self.assertAlmostEqual(run.step(x,r,j,.2)[0],-.2)

    def test_constructive(self):
        z,m = simple()
        c = run.theory.coefficients(z,dict(system=m))
        p = np.eye(92)[:-1]
        r = np.vstack((p-c['e'], -p-c['e']))
        x,trace = run.match(c,np.r_[.05*np.ones(91),1.],r,True)
        self.assertLess(np.max(abs(run.theory.margins(c,x))),1.e-8)
        self.assertTrue(np.all(np.diff(trace['errors'])<0))
