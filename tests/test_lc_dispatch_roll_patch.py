"""Synthetic necessary-condition checks for the frozen continuation splice."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_roll_patch as patch


class RollPatch(unittest.TestCase):
    def test_cash_interval_keeps_inherited_offset_and_signed_residual(self):
        price = np.array([.55, .62, .5])
        residual = 2.e-9*np.ones(3)
        old_quote = .56
        F = .553
        h = .1
        center = h*(F-old_quote)+residual[0]
        lo, hi = patch.cash_interval(price, residual, old_quote, (F,F), h, 0.)
        self.assertLessEqual(lo, center)
        self.assertGreaterEqual(hi, center)
        self.assertLessEqual(abs(.5*(hi+lo)-center), 1.e-15)
        self.assertLess(hi, 0.)

    def test_cash_interval_covers_all_prices_and_near_cap_displacements(self):
        prices = np.array([.54,.55,.57,.64])
        receipts = np.array([-2.,.1,2.,3.])*1.e-9
        in_quote, old_quote = (.552,.557), .56
        h, htol = .1, 2.e-9
        allowed = patch.cash_interval(prices, receipts, old_quote, in_quote, h, htol)
        for price in in_quote:
            for dh in (-htol, htol):
                # These admissible child residuals realize exactly the same
                # incoming face despite a shared, slightly shifted holding.
                b = h*(price-old_quote)
                after = receipts-dh*(prices-price)
                self.assertLess(max(abs(after)), patch.TOL)
                self.assertLessEqual(allowed[0], b)
                self.assertGreaterEqual(allowed[1], b)

    def test_plan_cost_difference_and_e38_envelope(self):
        q = np.array([.15,.22,.31])
        old_plan, new_plan, k = .25,.24, 2.
        cost = patch.plan_expense(q, old_plan, new_plan, k)
        np.testing.assert_allclose(cost, .5*k*((q-new_plan)**2-(q-old_plan)**2),
                                   atol=1.e-16, rtol=0.)
        old = np.array([1.,-1.,-1.])*1.e-10
        result = patch.resource_bound(q, old, (-.015,-.008), k)
        self.assertTrue(result['excluded'])
        for move in (-.015, -.011, -.008):
            actual = max(abs(old-patch.plan_expense(q, old_plan, old_plan+move, k)))
            self.assertGreaterEqual(actual, result['residual_lower'])
        self.assertFalse(patch.resource_bound(q, old, (-.015,.008), k)['excluded'])
        self.assertFalse(patch.resource_bound(np.full(3,.22), old, (-.015,-.008), k)['excluded'])

    def test_distinguishes_buying_credit_from_final_resource_failure(self):
        key = dict(values=[.547,.551,.550],F=.5505,H=.2285,limit=.09,unit=.008,
                   spot_scale=.56,quantity_scale=.22,qref=.22,forecast=.2284,
                   old_fin=0.,wealth=.2,next_face=.201,gamma_F=2.,financier=240000.)
        prices = np.array([.542,.55,.558,.559])
        Q = np.array([.222,.223,.224,.225])
        old = np.zeros(4)
        cash = np.zeros((4,2))
        h = [-.09,.09,0.]
        p = patch.bounds(key, prices, Q, old, cash, h, -.1, -.10001, 2.)
        self.assertTrue(p['debt_excluded'])
        self.assertTrue(p['resource']['excluded'])
        loose = patch.bounds(key, prices, Q, old, cash, h, -.09, -.10001, 2.)
        self.assertFalse(loose['debt_excluded'])
        self.assertTrue(loose['resource']['excluded'])
        close_tie = dict(key, values=[.549999999,.550000001,.550])
        with self.assertRaisesRegex(ValueError, 'strict projection'):
            patch.bounds(close_tie, prices, Q, old, cash, h, -.09, -.10001, 2.)


if __name__ == '__main__':
    unittest.main()
