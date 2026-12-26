from decimal import Decimal as D
from itertools import combinations_with_replacement, product
import unittest

from scripts.lc_evidence import delivery_use as use


class DeliveryUseTests(unittest.TestCase):
    def test_shared_quantity_of_distance_comparison(self):
        self.assertEqual(use.prefer((D(3), D(6)), (D(2), D(4))), (D(2), D(4)))
        self.assertEqual(use.prefer((D(-6), D(-3)), (D(2), D(4))), (D(-4), D(-2)))
        self.assertEqual(use.prefer((D(-1), D(1)), (D(-3), D(3))), (D(-3), D(1)))

    def test_breakpoint_verifier_matches_monotonic_calculation(self):
        intervals = tuple(combinations_with_replacement(map(D, range(-3, 4)), 2))
        for x, s in product(intervals, repeat=2):
            self.assertEqual(use.prefer(x, s), use.prefer_check(x, s))

    def test_strict_sign_leaves_zero_unresolved(self):
        self.assertEqual(use.classify((D(-4), D(-1))), 'negative')
        self.assertEqual(use.classify((D(1), D(4))), 'positive')
        self.assertEqual(use.classify((D(0), D(2))), 'crosses_zero')
        self.assertEqual(use.classify((D(-2), D(0))), 'crosses_zero')

    def test_reconcile_bridge_and_previous_month_planning(self):
        def measurement(value):
            return D(value), D('.5')

        panel = [
            dict(month='2026-09', q=measurement(50), i=measurement(20),
                 i0=measurement(30), use=measurement(70), lfp=measurement(250),
                 plan=measurement(230)),
            dict(month='2026-10', q=measurement(60), i=measurement(30),
                 i0=measurement(20), use=None, lfp=measurement(240), plan=measurement(240)),
        ]
        result = use.calculate(panel, 1)
        independent = use.calculate(panel, 1, verify=True)
        self.assertEqual(result, independent)
        sep = result['2026-09']
        self.assertEqual(sep['exit'], (D('58.5'), D('61.5')))
        self.assertEqual(sep['bridge'], (D(8), D(12)))
        self.assertEqual(sep['improvement'], (D(9), D(11)))
        self.assertEqual(use.classify(sep['lfp_surprise']), 'positive')
        self.assertIn('next_month', sep['material'])
        self.assertNotIn('next_month', result['2026-10']['material'])
        self.assertNotIn('bridge', result['2026-10'])

    def test_preregistered_calendar_and_coefficient_product(self):
        self.assertEqual(use.digest(use.DESIGN, True), use.DESIGN_HASH)
        self.assertEqual(use.previous('2026-01'), '2025-12')
        self.assertEqual(use.next_month('2026-12'), '2027-01')
        lo, hi = use.coefficients()
        self.assertGreater(lo, D('.23'))
        self.assertLessEqual(lo, hi)
        self.assertLess(hi, D('.3'))


if __name__ == '__main__':
    unittest.main()

