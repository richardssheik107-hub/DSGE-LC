import unittest
import copy
import numpy as np
from scripts.lc_evidence import dispatch_opening_scale as p


def example():
    m=np.array([1.,1.1,.4,.6,1.,.3,1.2,1.3])
    y=np.array([[0.,np.log(1.1),np.log(1.5),0.],[0.,-np.log(1.1),np.log(.5),0.]])
    return m,y


class TestOpening(unittest.TestCase):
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


    def test_center_witness_but_not_any_opening(self):
        m,y=example()
        l,r=p.project((m,m),y)
        self.assertTrue(.33<l<.4<r<.47)
        self.assertLess(l,r)

    def test_contains_original_when_rounding(self):
        m,y=example()
        a,b=p.project((m,m),y)
        l,r=p.project((m-.005,m+.005),y)
        self.assertLess(l,a)
        self.assertGreater(r,b)

    def test_control_uses_both_growth_targets(self):
        m,y=example()
        for i in (0,1):
            for j in (1,2):
                bad=y.copy()
                bad[i,j]*=-1.
                with self.assertRaises(ValueError):
                    p.project((m,m),bad)

    def test_previous_and_intermediate_levels(self):
        m,y=example()
        rows,_=p.system((m,m),y)
        x=np.array([1.,1.1,1.,.4,.6,.3,.4,.6,.3,1.])
        self.assertLess(np.max(rows@x),1.e-12)
        for j in range(9):
            self.assertGreater(np.max(rows@(x+.08*np.eye(10)[j])),.01)

    def test_path_alignment(self):
        ratios=np.array([.1,.7,.4])
        codes=np.zeros(192)
        codes[150]=1
        n,b=p.locate(ratios,(.2,.5),codes)
        self.assertEqual(b,[-1,1,0])
        self.assertEqual(n,dict(below=64,above=64,inside=64,physical=1))
        codes[23]=1
        with self.assertRaises(ValueError):
            p.locate(ratios,(.2,.5),codes)

    def test_ambiguous_misses(self):
        with self.assertRaises(ValueError):
            p.locate(np.array([.2]),(.2,.5),np.zeros(64))

    def test_public_when_installed(self):
        if not p.PUBLIC.exists():
            self.skipTest('Public aggregate not installed')
        result=p.read(p.PUBLIC)
        self.assertEqual(len(p.verify(result)),64)
        bad=copy.deepcopy(result)
        bad['rows'][p.DAYS[0]]['inside']+=64
        with self.assertRaises(ValueError):
            p.verify(bad)
