import unittest
from warnings import catch_warnings,filterwarnings
import numpy as np
from scipy.optimize import OptimizeWarning
from scripts.lc_evidence import dispatch_pair_support as p


def block(first=True):
    shape=(8,) if first else (8,8)
    q=np.ones(shape)
    own=q[...,None]*np.array([.4,.4,0.])
    ore=q[...,None]*np.array([.20,.20])
    return dict(w=q/8,q=q,free=.1*q,stock=.2*q,prev_stock=.2*q,free_floor=.1*q,
                batch=.4*q,toll=.2*q,flex=.54*q,picked=.458*q,slots=own.copy(),own=own,
                installed=own+np.array([.2,.2,0.]),ore=ore,ore_floor=ore.copy())


def box(q=1.,q2=1.,r1=.2,r2=.2,h=1.,h2=1.):
    mid=np.array([1.,q,.2,r1,q2,r2,h,h2])
    return mid,mid.copy()


def viable(left,right,obs,cap='slots',move=True):
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        return p.check(p.system(left,right,obs,cap,move,0)(0))


class PairChecks(unittest.TestCase):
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

    def test_fixed_sales_positive_control(self):
        self.assertTrue(viable(block(),block(False),box(),move=False))
        self.assertFalse(viable(block(),block(False),box(r1=.23),move=False))
        self.assertTrue(viable(block(),block(False),box(r1=.23)))

    def test_expansion_cannot_duplicate_minerals(self):
        a,b=block(),block(False)
        sample=box(1.21,1.21)
        self.assertFalse(viable(a,b,sample,'installed'))
        b['ore_floor']+=.01
        self.assertTrue(viable(a,b,sample,'installed'))

    def test_first_release_reduces_later_stock(self):
        a,b=block(),block(False)
        b['free_floor'][:]=.02
        self.assertFalse(viable(a,b,box(r1=.15,r2=.14)))
        self.assertTrue(viable(a,b,box(r1=.15,r2=.21)))

    def test_cannot_switch_midpoint(self):
        lo,hi=box(r1=.1,r2=.26)
        hi[3]=.3
        self.assertFalse(viable(block(),block(False),(lo,hi),move=False))

    def test_installed_is_not_the_original_ceiling(self):
        a,b=block(),block(False)
        self.assertFalse(viable(a,b,box(q=1.2)))
        self.assertTrue(viable(a,b,box(q=1.2),'installed'))

    def test_off_path_sibling_constrains_plan(self):
        a,b=block(),block(False)
        b['slots'][0,7]=0.
        self.assertFalse(viable(a,b,box()))
        b['slots'][0,7]=b['own'][0,7]
        self.assertTrue(viable(a,b,box()))

    def test_nonanticipation_across_siblings(self):
        a,b=block(),block(False)
        b['ore_floor'][0,5]=0.
        self.assertFalse(viable(a,b,box(1.4,h2=1.34),'installed'))
        b['ore_floor'][0,5]=.4
        self.assertTrue(viable(a,b,box(1.4,h2=1.0),'installed'))
