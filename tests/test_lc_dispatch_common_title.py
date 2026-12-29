import unittest
from warnings import catch_warnings,filterwarnings
import numpy as np
from scipy.optimize import OptimizeWarning
from scripts.lc_evidence import dispatch_common_title as t


def panel(y,q=1.,half=0.):
    row=np.array([q,q,y[0],y[1],q,y[2]])
    delta=np.array([0.,0.,half,half,0.,half])
    return row,row-delta,row+delta


def example():
    free=np.array([.4,.5,.56])
    own=np.array([.1,.1,.14])
    held=np.array([.16,.10,.27])
    y=np.column_stack((free,own,own,held,free+2*own+held))
    return y


def testable(y,a,b,tol=0.,opening=False):
    tables=[t.stock_intervals(s,tol) for s in (a,b)]
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        return t.carry.pair.check(t.matrix(y,tables,opening))


class TitleCheck(unittest.TestCase):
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


    def test_exact_fixed_weights_and_distinct_units(self):
        y=example()
        u=y[:,0]+y[:,1]
        a=(u+.5*y[:,2]+.23*y[:,3])*.4
        b=(u+.2*y[:,2]+.98*y[:,3])*2.6
        self.assertTrue(testable(y,panel(a),panel(b)))

    def test_incompatible_reversals(self):
        y=example()
        a=panel([.7,.1,.5])
        b=panel([.3,.8,.1])
        self.assertFalse(testable(y,a,b,.01,True))
        self.assertFalse(testable(y,b,a,.01,True))

    def test_cumulative_drift(self):
        y=np.tile(example()[0],(3,1))
        a=panel([.5,.49,.48])
        b=panel([.5,.51,.52])
        self.assertFalse(testable(y,a,b))
        self.assertTrue(testable(y,a,b,.01))
        self.assertFalse(testable(y,a,panel([.5,.51,.521]),.01))

    def test_interior_change_needs_own_bound(self):
        y=np.tile(example()[0],(3,1))
        a=panel([.5,.5,.5])
        b=panel([.5,.52,.46])
        self.assertFalse(testable(y,a,b,.01,True))

    def test_independent_endpoint_weights_forbidden(self):
        y=np.tile(example()[0],(3,1))
        a=panel([.5,.5,.5])
        b=panel([.5,.6,.5])
        self.assertFalse(testable(y,a,b,0.,True))

    def test_middle_observation_shared(self):
        y=np.tile(example()[0],(3,1))
        a=panel([.65,.65,.65])
        b=panel([.65,.648,.65],half=.001)
        self.assertTrue(testable(y,a,b))
        self.assertFalse(testable(y,a,panel([.65,.647,.65],half=.001)))

    def test_positive_units(self):
        with self.assertRaises(ValueError):
            t.stock_intervals(panel([0.,1.,1.]),0.)
