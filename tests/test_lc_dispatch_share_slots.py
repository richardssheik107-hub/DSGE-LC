"""Portable #784 tests on independent own and customer production examples."""
from copy import deepcopy
import unittest
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning

from scripts.lc_evidence import dispatch_share_slots as s


def panel(sc=.6):
    shape = (8,3)
    own = np.broadcast_to([.4,.2,.1],shape).copy()
    prior = np.array([.55,.3,.15])
    target = np.array([sc,.28,.18])
    return dict(w=np.full(8,.125),toll=np.full(shape,.05),toll_need=np.full(shape,.15),
                own=own,slots=np.broadcast_to([.50,.35,.20],shape).copy(),
                installed=np.broadcast_to([.80,.65,.40],shape).copy(),ore_floor=np.full((8,2),.60),
                low=np.full(8,.5),previous=prior,rates=np.stack((target/prior,)*2),
                day_ratio=1.,sign=np.array([1,-1,1]),
                steel=np.array([[1.,1.,1.],[1.,1.,1.]]))


class SameRouteTests(unittest.TestCase):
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

    def setUp(self):
        context = catch_warnings()
        context.__enter__()
        self.addCleanup(context.__exit__,None,None,None)
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)

    def test_share_capacity_once_without_relabelling_toll(self):
        r = panel()
        np.testing.assert_allclose(s.assigned_fraction(r),.75)
        dedicated = s.constraints(r,0,'route','dedicated')
        shared = s.constraints(r,0,'route','shared')
        for phase in (False,True):
            self.assertIsNone(s.lp(dedicated,phase=phase)[0])
            w,_=s.lp(shared,phase=phase)
            self.assertIsNotNone(w)
            np.testing.assert_allclose(w[4:7]+r['toll'][0],[.60,.28,.18])
            self.assertLessEqual(.75*(w[4]+r['toll'][0,0]),w[1]+s.TOL)
            self.assertGreater(w[4],.5)

    def test_physical_minimum_and_independent_dual_replay(self):
        r = panel(.8)
        self.assertIsNone(s.lp(s.constraints(r,0,'route','shared'))[0])
        problem = s.constraints(r,0,'route','standby')
        x,proof = s.lp(problem,prove=True)
        self.assertAlmostEqual(x[-1],.1)
        self.assertAlmostEqual(s.replay(problem,proof)['lower_bound'],.1)
        for axis,value in enumerate((.1,0.,0.)):
            x,_ = s.lp(s.constraints(r,0,'route','standby',axis),prove=True)
            self.assertAlmostEqual(x[-1],value)
        corrupt = deepcopy(proof)
        corrupt['dual'][0][0] += .1
        with self.assertRaises(ValueError):
            s.replay(problem,corrupt)

    def test_unavailable_installation_in_one_route_cannot_be_borrowed(self):
        r = panel(.8)
        r['installed'][:,0] = .56
        self.assertIsNone(s.lp(s.constraints(r,0,'route','installed'),phase=True)[0])
        r['installed'][:,0] = .61
        self.assertIsNotNone(s.lp(s.constraints(r,0,'route','installed'),phase=True)[0])

    def test_original_ore_remains_a_separate_hard_limit(self):
        r = panel(.8)
        r['ore_floor'][:,0] = .34
        self.assertIsNone(s.lp(s.constraints(r,0,'route','installed'),phase=True)[0])
        r['ore_floor'][:,0] = .36
        self.assertIsNotNone(s.lp(s.constraints(r,0,'route','installed'),phase=True)[0])

    def test_other_siblings_cannot_double_spend_common_reserve(self):
        r = panel(.8)
        r['slots'][:] = [.5,.16,.12]
        r['slots'][0] = [.5,.35,.2]
        r['low'][1:] = 1.2
        normal = s.constraints(r,0,'route','shared')
        self.assertIsNone(s.lp(normal,phase=True)[0])
        problem = s.constraints(r,0,'route','standby')
        _,proof = s.lp(problem,prove=True)
        # The required sum for each of the other seven siblings is .9
        # in activity units. Their recourse must cover their individual needs
        # without assigning extra physical resource from the target child.
        self.assertAlmostEqual(s.replay(problem,proof)['lower_bound'],.1)
        r['low'][1:] = 1.6
        problem = s.constraints(r,0,'route','standby')
        _,proof = s.lp(problem,prove=True)
        self.assertGreater(s.replay(problem,proof)['lower_bound'],.1)

    def test_portable_schema_needs_complete_counts_and_proofs(self):
        def stats(n):
            return dict(n=n,dedicated=n,shared=n,additional=0,installed_unresolved=0,peak=None)
        rows = {day:{key:stats(512 if day=='2026-03' else 64) for key in s.EVIDENCE}
                for day in s.src.DAYS}
        checks = {k:0. for k in ('primal','sign','stationarity','gap')}
        body = dict(id=784,source=s.signature(),exploration=s.read(s.REG)['exploratory_seal'],
                    source_panel='0'*64,rows=rows,proofs=dict(proofs=0,max_error=checks))
        s.verify(dict(body,fingerprint=s.src.pair.fingerprint(body)))
        rows[s.src.DAYS[0]]['route']['installed_unresolved'] = 1
        with self.assertRaisesRegex(ValueError,'Nested support counts'):
            s.verify(dict(body,fingerprint=s.src.pair.fingerprint(body)))


if __name__=='__main__':
    unittest.main()
