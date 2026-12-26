"""Artificial #496 restrictions. No local observations or solved trees are required."""
import unittest

import numpy as np

from scripts.lc_evidence import delivery_collateral as c
from tests.test_lc_delivery_reverse import example


def inherited():
    t,x,u = example()
    t.m.u = 3.
    t.m.p.collateral_bar = .2
    x[:,3] += .1
    x[:,4] = 1.
    x[:,11] = -.2
    x[:,14] = -.6
    return t,x,u


class DeliveryCollateralTests(unittest.TestCase):
    def test_kink_can_be_the_only_minimizer(self):
        # P = J + 3 max(2-J,0), 0<J<4. Checking only endpoints would reject P<3.
        bounds = c.envelope(0,4,1,2,.5,1,12,False)
        self.assertEqual((bounds['spot_inf'],bounds['spot_inf_closed']),(2.,True))
        self.assertEqual((bounds['spot_sup'],bounds['spot_sup_closed']),(6.,False))
        self.assertEqual(c.screen(bounds,3.,1.)['status'],'compatible')
        self.assertEqual(c.screen(bounds,1.9,1.)['status'],'contradicted')
        self.assertEqual(c.screen(bounds,2.,1.)['status'],'ambiguous')

    def test_open_hull_can_still_attain_a_constant_price(self):
        flat = c.envelope(0,4,1,4,.5,1,4,False)
        self.assertFalse(flat['stock_lower_closed'])
        self.assertEqual(flat['spot_inf'],flat['spot_sup'])
        self.assertTrue(flat['spot_inf_closed'] and flat['spot_sup_closed'])
        open_ends = c.envelope(0,4,1,0,.5,1,4,False)
        self.assertFalse(open_ends['spot_inf_closed'] or open_ends['spot_sup_closed'])
        clipped = c.envelope(-1,4,1,0,.5,1,4,False,floor=0.)
        self.assertEqual(clipped['spot_inf'],1.)
        self.assertFalse(clipped['stock_lower_closed'] or clipped['spot_inf_closed'])

    def test_corner_is_an_inequality(self):
        zero = c.envelope(1,4,1,0,.5,1,8,True)
        self.assertTrue(zero['stock_lower_closed'])
        self.assertEqual((zero['spot_inf'],zero['spot_inf_closed']),(0.,False))
        # J=0 admits n just below 4, so the supremum 8 uses no E24 equality.
        rushed = c.envelope(1,4,1,2,.5,1,8,True)
        self.assertEqual((rushed['spot_sup'],rushed['spot_sup_closed']),(8.,False))
        self.assertEqual((rushed['spot_inf'],rushed['spot_inf_closed']),(1.,True))
        t,x,u = inherited()
        x[:,18] = 0.
        self.assertEqual(c.independent(t,x,u)['stock_branch'],'corner')

    def test_recover_parent_kappa_and_opposite_positions(self):
        t,x,u = inherited()
        r = c.rev.reconstruct(t,x,u)
        out = c.independent(t,x,u,r)
        self.assertEqual((r['status'],out['status']),('compatible','contradicted'))
        self.assertAlmostEqual(out['kappa_minus'],.2*np.exp(.25))
        self.assertAlmostEqual(out['collateral_cap'],r['bond_price']*.2/(.2*np.exp(.25)*.6))
        self.assertLess(out['collateral_cap'],out['spot_inf'])
        # Substitution of the anchor would conceal this collateral failure.
        self.assertGreater(r['bond_price']*.2/(.2*.6),out['spot_inf'])
        x[:,14] *= -1
        self.assertEqual(out['slack_sup'],c.independent(t,x,u,r)['slack_sup'])
        x[0,3] += .001
        with self.assertRaises(ValueError):
            c.independent(t,x,u,r)

    def test_zero_position_has_no_spot_cap_but_needs_assets(self):
        t,x,u = inherited()
        x[:,15] = .6
        out = c.independent(t,x,u)
        self.assertIsNone(out['collateral_cap'])
        self.assertEqual(out['status'],'compatible')
        x[:,11] = 0.
        self.assertEqual(c.independent(t,x,u)['status'],'ambiguous')
        x[:,11] = .1
        self.assertEqual(c.independent(t,x,u)['status'],'contradicted')

    def test_separate_physical_screen_and_reverse_exclusions(self):
        t,x,u = inherited()
        x[:,14] = 0.
        x[:,4] = .2
        out = c.independent(t,x,u)
        self.assertEqual((out['status'],out['physical_status']),('compatible','contradicted'))
        self.assertEqual(out['physical_reason'],'empty_shipment_window')
        x[:,13] = t.m.p.debt_floors[2]
        out = c.independent(t,x,u)
        self.assertEqual(out['status'],'ineligible')
        self.assertIsNone(out['spot_inf'])

    def test_reject_stale_inputs_or_singular_shock_law(self):
        t,x,u = inherited()
        r = c.rev.reconstruct(t,x,u)
        with self.assertRaises(ValueError):
            c.independent(t,x,u,dict(r,bond_price=1.))
        t.m.p.shock_persistence[3] = 0.
        with self.assertRaises(ValueError):
            c.independent(t,x,u)


if __name__=='__main__':
    unittest.main()
