"""Portable #771 synthetic cases. No survey or tree data required."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_buffer_need as b, delivery_prior_resource as independent
from tests.test_lc_dispatch_receiving_budget import example


class BufferNeed(unittest.TestCase):
    def test_crosscheck_independent_log_odds(self):
        r = example()
        p = SimpleNamespace(**dict(r,labor_share=r['alpha_n'],labor_weight=r['chi'],
                                   labor_elasticity_power=r['eta'],gamma=(r['gamma_W'],)))
        for f,z in [(.12,.6),(.49,.03),(.5,.0),(.59,.23)]:
            pi = r['P']+r['flex_k']*max(0.,f-r['flex_star'])
            m = b.clearing(r,f,z)
            err,lw,ly = independent.market(p,r['omega'],r['Q'],f+z,r['picked'],pi,1.)
            self.assertAlmostEqual(m['price'],pi)
            self.assertAlmostEqual(m['revenue'],pi*(f+z)/r['alpha_s'])
            np.testing.assert_allclose([m['wage'],m['output'],m['consumption_W']],
                                       np.exp([lw,ly,-err]),rtol=1.e-11,atol=1.e-11)

    def test_original_margin_and_zero_draw(self):
        r = example()
        for f in (.2,.5,r['flex']):
            old,_ = b.budget.evaluate(r,f)
            self.assertAlmostEqual(b.room(r,f,0.),old[4],places=11)
        self.assertEqual(b.need(r,.1,r['flex'])['ratio'],0.)

    def test_resource_slope_across_both_kinks(self):
        r = example()
        r['free0'] = .2
        right = .66
        baseline = b.need(r,.21,right)
        for z in (0.,.015,.58):
            f = np.linspace(.21,right,51)
            vals = [b.room(r,x,z) for x in f]
            self.assertGreater(min(np.diff(vals)/np.diff(f)),baseline['slope'])
        for f in (.21,.65):
            h = 1.e-6
            direct = (b.cost(r,f+h)[0]-b.cost(r,f-h)[0])/(2*h)
            self.assertAlmostEqual(direct,b.cost(r,f)[1])

    def test_binding_tolerance_and_endpoint_lower_bound(self):
        r = example()
        cut = b.need(r,0.,.23)
        self.assertGreater(cut['ratio'],0.)
        self.assertAlmostEqual(cut['z'],cut['ratio']*r['Q'])
        self.assertAlmostEqual(cut['edge'],-b.TOL,places=12)
        for f in np.linspace(.01,.23,20):
            self.assertLess(b.room(r,f,cut['z']-1.e-6),-b.TOL)
        self.assertGreater(b.room(r,.23,cut['z']+1.e-6),-b.TOL)
        r['output'] += cut['margin']+.5*b.TOL
        self.assertEqual(b.need(r,.1,.23)['z'],0.)
        r['output'] += b.TOL
        self.assertGreater(b.need(r,.1,.23)['z'],0.)

    def test_no_illegal_receipt_or_unproved_slope(self):
        r = example()
        for x in ((0.,.01),(.1,-.01)):
            with self.assertRaises(ValueError):
                b.clearing(r,*x)
        with self.assertRaises(ValueError):
            b.need(r,.3,.2)
        with self.assertRaises(ValueError):
            b.need(r,.1,.75)
        r['k_stock'] = 1000.
        with self.assertRaises(ValueError):
            b.need(r,.1,.66)

    def test_signed_loss_and_rounding(self):
        self.assertEqual(b.direction(100,99,.99,0.),-1)
        self.assertEqual(b.direction(100,99,1.,0.),1)
        self.assertEqual(b.direction(100,99,1.,.5),0)
        self.assertEqual(b.direction(100,101,1.,.5),-1)
        self.assertEqual(b.direction(100,101,1.,2.),0)
        self.assertEqual(b.direction(100,95,.99,.5),1)

    def test_delayed_calendar_and_actual_formation_month(self):
        self.assertEqual(b.endpoints('2026-03'),('2026-01','2026-02'))
        self.assertEqual(b.endpoints('2025-05'),('2025-03','2025-04'))
        self.assertEqual(b.endpoints('2024-08'),('2024-06','2024-07'))
        self.assertEqual(len(b.DAYS),20)
        self.assertNotIn('2025-03',b.DAYS)
        self.assertEqual(len(b.signature()),64)

    def test_no_stitching_and_no_same_day_credit(self):
        day = '2024-08'
        x,y = b.endpoints(day)
        cuts = dict(parent_start=y+'-01',announcement='2024-08-05',score='2024-08-12')
        issues = {'2024-07-15':{x:50},'2024-07-19':{y:40}}
        s = b.published_stock(day,dict(cuts=cuts,issues=issues))
        self.assertIsNone(s['latest'])
        self.assertIsNone(s['earlier_cover']['score'])
        issues.update({'2024-08-05':{x:50,y:40},'2024-08-13':{x:30,y:40}})
        s = b.published_stock(day,dict(cuts=cuts,issues=issues))
        self.assertTrue(s['revised'] and s['changed'])
        self.assertIsNone(s['earlier_cover']['announcement'])
        self.assertEqual(s['first_clock']['announcement'],'same_day')
        self.assertEqual(s['earlier_cover']['score'],'2024-08-05')
        self.assertEqual(s['latest'],'2024-08-13')
        self.assertEqual(s['editions'][s['latest']]['lossless'][0],-1)


if __name__=='__main__':
    unittest.main()
