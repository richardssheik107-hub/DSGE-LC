"""Portable checks for the exact spread, original coverage and public receipt."""

from datetime import date
from fractions import Fraction
import unittest

from scripts.lc_evidence import delivery_spread as spread
from scripts.lc_evidence.record import read


class RouteSpread(unittest.TestCase):
    def test_inclusive_rounding_envelope(self):
        self.assertEqual(spread.compare(5, 7, 2), 0)
        self.assertEqual(spread.compare(5, 3, 2), 0)
        self.assertEqual(spread.compare(5, 8, 2), 1)
        self.assertEqual(spread.compare(5, 2, 2), -1)

    def test_ratio_can_disagree_with_difference(self):
        def pair(day, sc, mica, sc_profit, mica_profit):
            half = Fraction(1, 2)
            return date.fromisoformat(day), dict(date_info={'available': date.fromisoformat(day)},
                      costs=[(Fraction(sc), half), (Fraction(mica), half)],
                      profits=[(Fraction(sc_profit), half), (Fraction(mica_profit), half)])

        pairs = dict([pair('2026-08-10', 70, 50, 5, 25), pair('2026-08-17', 100, 75, 6, 11)])
        original = dict(eligible=['2026-09'], scored=['2026-09'], counts=dict(same=1, opposite=0, flat=0))
        rows = spread.sensitivity(pairs, {'2026-08': (3, 2), '2026-09': (2, 2)}, original)
        self.assertEqual(rows['months']['2026-09'],
                         dict(spread_to_ratio='opposite', spread_to_output='opposite', ratio_to_output='same'))
        self.assertEqual(rows['same_sale_price_compatible'], 1)
        self.assertFalse(rows['fixed_cost_ratio_compatible'])
        self.assertEqual(rows['months']['2026-08'], 'missing_cost')

    def test_public_result(self):
        public = spread.verify(read(spread.OUT))['tiers']
        before, after = public['baseline'], public['current']
        self.assertEqual(before['spread_to_output'], {'same': 2})
        self.assertEqual(after['spread_to_output'], {'same': 2, 'opposite': 1})
        self.assertEqual(after['months']['2026-11']['spread_to_ratio'], 'opposite')
        self.assertEqual(after['same_sale_price_compatible'], 1)
        self.assertFalse(after['fixed_cost_ratio_compatible'])


if __name__ == '__main__':
    unittest.main()
