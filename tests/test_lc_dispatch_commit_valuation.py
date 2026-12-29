import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_valuation as run

c = run.core


class JointPrices(unittest.TestCase):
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


    def test_projection(self):
        P = np.array([[.5,.3],[1.,1.],[2.,2.]])
        y = 1./(P+.2)
        b = np.array([[.1,.7],[1.,1.],[2.,2.]])
        a = c.planes.project(P,y,b)
        for spot in np.geomspace(1.e-5,1.e3,200):
            self.assertLess(np.max(a-b*spot-1./(spot+.2)),1.e-12)
        with self.assertRaises(ValueError):
            c.planes.project(P[::-1],y,b)

    def test_value(self):
        z = dict(alpha_s=.4,alpha_c=.2,picked2=np.full((8,8),.4),flex2=np.ones((8,8)),
                 flex_star=.4,flex_k=.5)
        rows = c.revenue(z,3,np.zeros(8),np.full(8,1.8),np.zeros(8),np.full(8,2.))
        rng = np.random.default_rng(796)
        for _ in range(100):
            f = 2.*rng.random(8)
            p = 1.8*rng.random(8)
            x = c.C+f@c.FLEX+p@c.LATER+(1.25*f*(p+.5*np.maximum(f-.4,0.)))@c.V
            self.assertLessEqual(np.max(rows@x),1.e-12)
        self.assertGreater(np.max(rows@(x-11.*c.V[1])),1.)

    def test_timing(self):
        z = dict(P=.5,prob1=np.full((8,8),.125),M_I1=np.ones((8,8)),M_D1=np.ones((8,8)))
        r = dict(h1=np.zeros((8,3)),volume=1.,prob2=z['prob1'],M2=np.ones((8,8,4)))
        q = np.zeros((2,4))
        rows,last,_,_,_,_ = c.prices(z,r,0,0,q)
        x = c.C+.5*(c.P+c.FORWARD+c.LATER.sum(0))
        self.assertLessEqual(np.max(rows@x),1.e-12)
        self.assertGreater(np.max(rows@(x+.02*c.LATER[0])),.01)
        self.assertGreater(np.max(last@(x+.02*c.LATER[0])),.001)
        r['h1'][0,2] = 1.
        with self.assertRaises(ValueError):
            c.prices(z,r,0,0,q)

    def test_ordered_gate(self):
        e = np.eye(4)
        one = np.array([-e[0],e[0]-e[3]])
        bad = np.array([2.*e[3]-e[0]])
        for edition in 'AB':
            result,proof = run.assess(dict(blocks=(one,one,bad,bad),interior=True),edition)
            self.assertEqual([i['ok'] for i in result['steps']],[True,True,False,False])
            self.assertTrue(result['steps'][1]['carried'])
            self.assertTrue(result['steps'][3]['subset'])
            self.assertIsNone(result['exact'])
            self.assertEqual(len(proof),2)
