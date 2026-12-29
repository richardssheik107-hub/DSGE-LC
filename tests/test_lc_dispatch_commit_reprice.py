import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_reprice as c


class Reprice(unittest.TestCase):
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


    def test_upper(self):
        a = dict(P=np.ones(72))
        obs = np.array([[-.005,1.,1.,1.],[.015,1.,1.,1.]])
        p = c.prices(a,10.,obs)
        self.assertLess(p[1,0],10.)
        self.assertAlmostEqual(p[1,8],10.*np.exp(.025-1.e-10))
        self.assertEqual(p[1,7],p[1,0])

    def test_balance(self):
        a = dict(q=np.ones(8),flex=np.full(8,.4))
        b = dict(q=np.ones((8,8)),flex=np.full((8,8),.5))
        g = c.flows(a,b,2,3)
        x = np.ones(15)
        x[1:3] = .01,.03
        x[9] = 1.02
        np.testing.assert_allclose(g@x,[.39,.4999])

    def test_nonintersection(self):
        e = np.eye(15)
        rows = np.array([-e[0],e[0]-e[-1]])
        tau = np.array([[.7*e[-1]-e[0],e[0]-.4*e[-1]],
                        [1.1*e[-1]-e[0],e[0]-.5*e[-1]]])
        for edition in 'AB':
            results,_ = c.solve(rows,tau,edition)
            self.assertEqual([[a['accept'] for a in q] for q in results],
                             [[True,True,False],[False,True,False]])
            self.assertTrue(results[1][-1]['subset'])

    def test_reuse(self):
        e = np.eye(15)
        rows = np.array([-e[0],e[0]-e[-1]])
        tau = np.array([[-e[0],-e[0]],[-e[0],-e[0]]])
        for edition in 'AB':
            q,w = c.solve(rows,tau,edition)
            self.assertTrue(q[0][-1]['shared'] and q[1][-1]['shared'])
            self.assertEqual(len(w),4)
