"""Synthetic checks for #857. No private data or model solve."""
import itertools
import unittest

import numpy as np

from scripts.lc_evidence.dispatch_industry_capacity_shift import (
    Box, UNIT, critical_bound, optimize, simulate,
)


PARAMS = (.97, .45, .80)
MONTHS = tuple(f'2025-{i:02}' for i in range(1,10))


def base():
    starts = (3000,4000,2000,0,0,0)
    q = [simulate(9, (13000,0,0,0,0,*starts), PARAMS),
         simulate(9, (8000,0,0,0,0,*(s/3 for s in starts)), PARAMS)]
    return np.column_stack(q)


class TestCapacityShift(unittest.TestCase):
    def test_queue_and_fixed_share(self):
        stock = base()
        np.testing.assert_allclose(stock[3]-PARAMS[0]*stock[2], [.45*3000,.45*1000])
        out = optimize(Box(stock, stock, PARAMS, MONTHS, 'none'), True)
        self.assertEqual(out['status'], 'certified')
        self.assertAlmostEqual(out['upper_t'], 0.)
        self.assertAlmostEqual(out['share'], .75)
        for p in (0,1):
            routes = np.column_stack((stock[:,0] if p else 13000*.97**np.arange(9),
                                      stock[:,1] if not p else 8000*.97**np.arange(9)))
            r = optimize(Box(routes,routes,PARAMS,MONTHS,'none'),True)
            self.assertEqual(r['status'],'certified')
            self.assertAlmostEqual(r['share'],float(p))

    def test_switch_replay_conserves_capacity_and_is_bounded(self):
        stock = base()
        stock[6] += [1100,-1100]
        out = optimize(Box(stock, stock, PARAMS, MONTHS, 'switch'), True)
        self.assertEqual(out['status'],'certified')
        self.assertGreater(out['lower_t'],0.)
        self.assertLessEqual(out['upper_t'],1100.001)
        path = out['witness']
        np.testing.assert_allclose(path['effective_t'],stock,atol=.0005)
        np.testing.assert_allclose(np.sum(path['structural_t'],axis=1),stock.sum(axis=1),atol=.0005)
        np.testing.assert_allclose(path['idle_t'],0.)
        self.assertLess(path['error_t'],.0005)

    def test_switch_cannot_cover_missing_sum_with_forbidden_cohorts(self):
        stock = base()
        stock[4] -= [700,250]
        forbidden = tuple(itertools.product(range(6), range(2)))
        all_dormant = optimize(Box(stock,stock,PARAMS,MONTHS,'switch',forbidden=forbidden),False)
        self.assertEqual(all_dormant['status'],'rejected_to_ceiling')
        joint = optimize(Box(stock,stock,PARAMS,MONTHS,'both'), True)
        self.assertEqual(joint['status'],'certified')
        self.assertGreater(joint['lower_t'],0.)
        self.assertLessEqual(joint['upper_t'],950.001)
        p=joint['witness']
        np.testing.assert_allclose(np.sum(p['structural_t'],axis=1)-np.sum(p['idle_t'],axis=1),
                                   stock.sum(axis=1),atol=.0005)

    def test_event_mask_and_joint_analytic_bound(self):
        params = (.97,.45,.80)
        profile = np.array([simulate(9, [13000,0,0,0,0,0,0,0,0,500,0],params),
                            simulate(9, [8000,0,0,0,0,0,0,0,0,200,0],params)]).T
        d=critical_bound(profile,profile,params,MONTHS)
        self.assertAlmostEqual(d['sc']['gap_t'],225.)
        self.assertAlmostEqual(d['mica']['gap_t'],90.)
        self.assertFalse(d['joint']['switch_possible'])
        active={'2025-06','2025-07','2025-08'}
        forbidden=((4,0),(4,1))
        for mode in ('switch','idle','both'):
            fit = optimize(Box(profile,profile,params,MONTHS,mode,active,forbidden),False)
            if mode == 'switch':
                self.assertEqual(fit['status'],'rejected_to_ceiling')
            else:
                self.assertGreaterEqual(fit['upper_t'],d['joint']['idle_or_both_t']-.0005)
                witness=fit['witness']
                k=[i for i,m in enumerate(MONTHS) if m not in active]
                np.testing.assert_allclose(np.asarray(witness['idle_t'])[k],0.)
                np.testing.assert_allclose(np.asarray(witness['net_to_sc_t'])[k],0.)
                np.testing.assert_allclose(np.asarray(witness['cohorts_t'])[:,9],0.)

    def test_interval_lp_is_outer_and_dual_charges_residual(self):
        A = np.array([[-1., -1.]])
        ub, cost, rhs = np.array([1.,2.]), np.array([1.,2.]), np.array([-2.])
        self.assertLessEqual(Box.dual_bound(A,rhs,ub,cost,[-2.]),3.)
        box = Box(base(),base(),PARAMS,MONTHS,'none')
        self.assertFalse(box.attempt(.74,.76)['rejected'])
        self.assertFalse(box.attempt(.75,.75,point=True)['rejected'])
        self.assertTrue(box.attempt(.73,.74)['rejected'])
        self.assertTrue(box.attempt(.76,.77)['rejected'])
        self.assertGreater(UNIT,0.)


if __name__ == '__main__':
    unittest.main()
