"""#505 algebraic controls. No observations or private archives."""
import unittest
from types import SimpleNamespace

from scripts.lc_evidence import delivery_wealth as wealth
from tests.test_lc_delivery_prior_resource import artificial


def candidate(old_face,history=True):
    p = SimpleNamespace(alpha_s=.25,labor_share=.6,al=1.,labor_weight=1.,
                        gamma=(1.,),labor_elasticity_power=1.,debt_floors=(-.5,-.3,-.7))
    # Revenue one, payroll 1.44. The incoming old face is paid at par.
    market = dict(wage=1.2,output=1.24,sales=.25,spot=1.)
    return wealth.face(p,.5,(old_face+.44)/.8,.8,1.,market,history)


class WorkerFaceTests(unittest.TestCase):
    def test_worker_receives_old_face_at_par(self):
        r = candidate(-.2)
        self.assertAlmostEqual(r['old_face'],-.2)
        self.assertAlmostEqual(r['payroll'],1.44)
        self.assertAlmostEqual(r['expenditure'],1.24)
        self.assertAlmostEqual(r['floor_gap'],.3)
        self.assertAlmostEqual(r['ceiling_gap'],1.2)
        self.assertEqual(r['face_status'],r['clearing_status'])
        self.assertEqual(r['face_status'],'compatible')

    def test_weak_floor_and_ceiling_with_tolerance(self):
        for eps in (0.,wealth.EPS/2.,-wealth.EPS/2.):
            self.assertEqual(candidate(-.5+eps)['face_status'],'ambiguous')
            self.assertEqual(candidate(1.+eps)['clearing_status'],'ambiguous')
        self.assertEqual(candidate(-.501)['face_status'],'contradicted')
        self.assertEqual(candidate(-.501)['clearing_status'],'contradicted')
        self.assertEqual(candidate(1.001)['face_status'],'compatible')
        self.assertEqual(candidate(1.001)['clearing_status'],'contradicted')
        for value,code in [(-.51,'worker_below_floor'),(1.01,'worker_above_ceiling')]:
            self.assertEqual(wealth.joint({'status':'compatible'},candidate(value),True),
                             ('contradicted',code))

    def test_clearing_is_conditional_on_an_earlier_date(self):
        r = candidate(1.1,False)
        self.assertIsNone(r['ceiling_gap'])
        self.assertEqual(r['clearing_status'],'ineligible')
        self.assertEqual(wealth.joint({'status':'compatible'},r,False),('compatible','necessary_only'))
        self.assertEqual(wealth.union(['contradicted','ineligible']),'ambiguous')
        self.assertEqual(wealth.union(['contradicted','compatible']),'compatible')
        self.assertEqual(wealth.union(['ineligible','ineligible']),'ineligible')

    def test_complete_control_and_resource_failure_are_distinct(self):
        t,x,u = artificial()
        u[:,10]=4.
        source = wealth.resource.independent(t,x,u)
        result = wealth.independent(t,x,u,source)
        self.assertEqual(len(result['branches']),5)
        self.assertEqual(result['reason'],'resource_excluded')
        for name,trial in result['branches'].items():
            self.assertIsNotNone(trial['old_face'])
            self.assertLess(trial['payroll_error'],wealth.EPS)
            self.assertEqual(trial['ceiling_gap'] is None,name in wealth.OPEN)
        source['branches']['positive']['spot']+=.001
        with self.assertRaises(ValueError):
            wealth.independent(t,x,u,source)
        with self.assertRaises(ValueError):
            wealth.independent(t,x[:-1],u[:-1])
        with self.assertRaises(ValueError):
            wealth.independent(t,x[::-1],u[::-1])

    def test_no_assumed_wage_for_missing_or_inconsistent_candidates(self):
        t,x,u = artificial()
        p=t.m.p
        r=wealth.face(p,.1,.1,.9,1.,{},False)
        self.assertIsNone(r['old_face'])
        self.assertEqual(wealth.joint({'status':'ambiguous'},r,False),('ambiguous','missing_candidate'))
        bad = dict(wage=1.,output=3.,spot=1.,sales=.1)
        r=wealth.face(p,.1,.1,.9,1.,bad,True)
        self.assertIsNone(r['old_face'])
        self.assertEqual(r['face_status'],'ambiguous')
        x[:,11]=p.debt_floors[0]
        skipped=wealth.independent(t,x,u)
        self.assertEqual(skipped['status'],'ineligible')
        self.assertEqual(skipped['branches'],{})

    def test_incremental_exclusion_at_same_signed_candidate(self):
        t,x,u = artificial()
        source = wealth.resource.independent(t,x,u)
        result = wealth.independent(t,x,u,source)
        self.assertEqual(result['resource_status'],'compatible')
        self.assertEqual(result['face_status'],'contradicted')
        self.assertEqual(result['reason'],'worker_below_floor')
        self.assertEqual(result['status'],'contradicted')
        for name in wealth.HISTORY:
            self.assertAlmostEqual(result['branches'][name]['old_face'],
                                   result['branches'][name+'_open']['old_face'])


if __name__=='__main__':
    unittest.main()
