"""#777 independent synthetic cases for support, caps and publication."""
import copy
import unittest
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning

from scripts.lc_evidence import dispatch_line_reserve as m


def parent():
    shape = (8,3)
    slots = np.broadcast_to([.48,.54,.21],shape).copy()
    installed = np.broadcast_to([.8,.8,.4],shape).copy()
    return dict(w=np.full(8,.125),toll=np.full(shape,.05),toll_need=np.full(shape,.03),
                own=np.broadcast_to([.34,.32,.19],shape).copy(),slots=slots,installed=installed,
                ore_floor=np.full((8,2),.5),low=np.full(8,.88),previous=np.array([.6,.3,.1]),
                steel=np.array([[1.,.95,.95],[1.,.95,.95]]),
                rates=np.array([[1.50,.95,1.01],[1.60,1.05,1.09]]),sign=np.array([1,0,1]),
                day_ratio=1.)


def fits(r,observed,cap='installed',ore='keep',clock='monthly',j=0):
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        problem = m.feasible_system(r,j,clock,cap,ore,observed)
        original = m.feasible(problem,'highs-ds')
        if m.feasible(problem,'phase1')!=original:
            raise AssertionError('Direct feasibility and the primal/dual slack proof differ')
        return original


class LineReserveTests(unittest.TestCase):
    def test_common_peak_budget_and_component_peaks_are_distinct(self):
        running = np.array([[.8,.2,.2],[.2,.8,.2]])
        installed = np.tile([1.,1.,.25],(2,1))
        b,total = m.reservation(installed,running,1.,'both')
        np.testing.assert_allclose(b,[.8,.8,.2])
        self.assertAlmostEqual(total,1.2)
        b,total = m.reservation(installed,running,31./28.,'installed')
        np.testing.assert_allclose(b,installed[0])
        self.assertIsNone(total)
        b,total = m.reservation(installed,running,28./31.,'pool')
        np.testing.assert_allclose(b,installed[0])
        self.assertAlmostEqual(total,1.2*28./31.)

    def test_steel_joint_direction_and_route_magnitude_do_not_splice(self):
        r = parent()
        self.assertTrue(fits(r,'steel','line'))
        self.assertFalse(fits(r,'joint','line'))
        self.assertTrue(fits(r,'joint','installed'))
        self.assertFalse(fits(r,'route','installed','free'))  # printed sc lower .90 > .85 available
        r['rates'][:] = [[1.02,.95,1.01],[1.09,1.05,1.09]]
        self.assertTrue(fits(r,'route','installed','free'))
        r['steel'][:] = [[1.,2.5,2.5],[1.,2.5,2.5]]
        self.assertFalse(fits(r,'steel','installed','free'))
        self.assertTrue(fits(r,'route','installed','free'))

    def test_other_siblings_share_reserved_hours_and_protected_ore(self):
        r = parent()
        r['installed'][:] = [1.,1.,.25]
        r['toll'][:] = .02
        r['toll_need'][:] = .02
        r['slots'][:] = [.2,.8,.20]
        r['slots'][0] = [.8,.2,.20]
        r['own'][:] = [.14,.72,.17]
        r['own'][0] = [.77,.03,.02]
        r['ore_floor'][:] = [.01,.07]
        r['low'][:] = .97
        r['low'][0] = .80
        r['rates'][:] = [1.25,.10,.50]
        self.assertTrue(fits(r,'route','line','keep'))
        self.assertFalse(fits(r,'route','pool','keep'))
        self.assertTrue(fits(r,'route','pool','free'))
        self.assertFalse(fits(r,'route','both','keep'))
        relaxed = copy.deepcopy(r)
        relaxed['low'][1:] = .20
        self.assertTrue(fits(relaxed,'route','both','keep'))

    def test_all_siblings_use_the_same_printed_q0(self):
        r = parent()
        r['toll'][:] = 0.
        r['toll_need'][:] = 0.
        r['installed'][:] = [.5,.4,.1]
        r['low'][:] = .91
        r['steel'][:] = [[.85,.86,.96],[1.05,.86,.96]]
        self.assertFalse(fits(r,'steel','installed','free'))
        actual_only = copy.deepcopy(r)
        actual_only['steel'][:,1] = [.1,2.]
        self.assertTrue(fits(actual_only,'steel','installed','free'))
        plan_only = copy.deepcopy(r)
        plan_only['steel'][:,2] = [.1,2.]
        self.assertTrue(fits(plan_only,'steel','installed','free'))

    def test_ore_redundancy_is_line_specific_and_salt_has_no_ore_gate(self):
        r = parent()
        r['ore_floor'][:] = [.01,1.]
        r['day_ratio'] = 31./28.
        pane = {k:y[None,...] for k,y in r.items()
                if k in ('previous','toll','toll_need','slots','installed','own','ore_floor')}
        pane['rates'] = r['rates']
        pane['day_ratio'] = r['day_ratio']
        flags = m.line_bounds(pane)
        self.assertTrue(flags['ore_over'][...,0].all())
        self.assertFalse(flags['ore_above_installed'][...,0].any())
        self.assertTrue(flags['ore_above_installed'][...,1:].all())
        self.assertFalse(flags['ore_over'][...,2].any())

    def test_portable_aggregation_rejects_non_nested_release(self):
        def row(n):
            cases = {c:{b:{o:dict.fromkeys(m.EVIDENCE,0) for o in m.ORE}
                        for b in m.RESERVE} for c in m.CLOCK}
            lines = {line:dict.fromkeys(m.ROUTES,0) for line in m.DIAG}
            for name in m.DIAG[-3:]:
                lines[name]['salt'] = n*8
            return dict(parents=n,addresses=n*8,cases=cases,lines=lines)
        rows = {d:row(64 if d=='2026-03' else 8) for d in m.DAYS}
        body = dict(id=777,source=m.signature(),inputs='0'*64,rows=rows)
        good = dict(body,fingerprint=m.pair.fingerprint(body))
        m.verify(good)
        rows[m.DAYS[0]]['cases']['monthly']['both']['keep']['steel'] = 1
        bad = dict(body,fingerprint=m.pair.fingerprint(body))
        with self.assertRaisesRegex(ValueError,'Aggregate ore ordering'):
            m.verify(bad)


if __name__ == '__main__':
    unittest.main()
