"""Synthetic #808 counterexamples, batch identities and coverage tests."""
from fractions import Fraction as F
import unittest

from scripts.lc_evidence import dispatch_supply_scope as scope


def row(q=100, stock=100, use=120, imp=21):
    return dict(Q=q, R=stock, B=use, M=imp, I=3, X=2)


class SupplyScope(unittest.TestCase):
    def test_slot_extrema(self):
        values = tuple(map(F, [100, 100, 80, 130, 12, 3, 4]))
        for h in (0, F(1, 2), 2):
            item = scope.bounds(values, h)
            c = scope.order_limit(values, h)/2
            self.assertEqual(scope.corners(values, h, c), item)
            self.assertEqual(item['gate'], (119-F(299, 100)*h, 119+F(299, 100)*h))
            self.assertEqual(item['slack'], (1-F(499, 100)*h, 1+F(499, 100)*h))
            self.assertEqual(scope.status(item), 'inside' if not h else 'unresolved')

    def test_all_inequality_cases(self):
        for b, m, expected in ((99, 2, 'inside'), (120, 21, 'inside'),
                               (120, 20, 'short'), (98, 10, 'excess')):
            values = tuple(map(F, [100, 100, 100, b, m, 3, 4]))
            self.assertEqual(scope.status(scope.bounds(values, 0)), expected)

    def test_small_stock_or_batch(self):
        for row0 in ([100, 2, 2, 130, 12, 3, 4], [2, 100, 50, 130, 12, 3, 4],
                     [100, 10, 109, 130, 12, 3, 4]):
            values = tuple(map(F, row0))
            lim = scope.order_limit(values, 0)
            scope.corners(values, 0, lim/2)
            with self.assertRaises(ValueError):
                scope.corners(values, 0, lim)

    def test_excluded_dates_and_nonpositive_gate(self):
        dates = ['2025-04', '2025-05', '2025-06']
        panel = {d:row() for d in dates}
        with self.assertRaises(ValueError):
            scope.summarize(panel, dates[::2], 0)
        panel['2025-05']['R'] = 199
        with self.assertRaises(ValueError):
            scope.summarize(panel, dates, 0)

    def test_stock_level_reused_once(self):
        dates = ['2025-04', '2025-05', '2025-06']
        panel = dict(zip(dates, [row(), row(stock=110), row()], strict=True))
        record = scope.summarize(panel, dates, 0)
        self.assertEqual(record['exceptions']['short'], ['2025-05'])
        self.assertEqual(record['intersection_ppm'], [907500, 741667])
        self.assertEqual(record['counts']['inside'], 1)
        self.assertTrue(record['lots'])

    def test_not_enough_room_for_other_uses(self):
        dates = ['2025-04', '2025-05']
        panel = {d:row() for d in dates}
        panel['2025-05']['I'] = 10
        with self.assertRaises(ValueError):
            scope.summarize(panel, dates, 0)


if __name__ == '__main__':
    unittest.main()
