"""#806 synthetic prefix, scope, rounding, calendar and receipt checks."""
import itertools
import unittest
from fractions import Fraction

from scripts.lc_evidence import dispatch_external_supply as audit


def row(use, q, imp=11):
    return dict(B=use, Q=q, I=3, D=use+3, X=2, M=imp, S=q+imp-2, R=5, C=4, O=6, T=15)


class ExternalSupply(unittest.TestCase):
    def test_prefix_shortage_cannot_be_cured_retroactively(self):
        for method in ('A', 'B'):
            self.assertEqual(audit.closed(3, [9, 4, 6], [4, 10, 1], method), [2, 2, 2])
            self.assertEqual(audit.closed(3, [9, 4, 9], [4, 10, 1], method), [2, 2, 4])
            self.assertEqual(audit.closed(3, [4, 4], [1, 4], method), [0, 0])

    def test_intervals_dominate_every_corner(self):
        first = row(17, 11)
        block = [row(28, 7), row(10, 21)]
        a = audit.bounds(first, block, 2, 'A')
        self.assertEqual(a, audit.bounds(first, block, 2, 'B'))
        summary, steps = a
        for k in ('T', 'R'):
            gaps = []
            for dr, db, dc, dq, ds in itertools.product((-2, 2), repeat=5):
                demand = [28+db, 10+dc]
                shortage = audit.closed(first[k]+dr, demand, [7+dq, 21+ds], 'B')[-1]
                gaps.append(shortage*200)
                share = Fraction(shortage*audit.PPM, sum(demand))
                self.assertTrue(summary[k][0] <= share <= summary[k][1])
            self.assertEqual([min(gaps), max(gaps)], [v[-1] for v in steps[k]])
        self.assertLess(summary['T'][0], summary['R'][0])

    def test_trade_restores_or_misses_first_prefix(self):
        for imp in (5, 10):
            s, _ = audit.bounds(row(18, 17), [row(29, 12, imp), row(4, 40)], .5, 'A')
            self.assertEqual(s['trade_covers_all'], imp == 10)

    def test_calendar(self):
        p = {d:row(13, 9) for d in audit.months('2025-01', '2025-05')}
        self.assertEqual(len(list(audit.windows(p))), 10)
        p.pop('2025-03')
        with self.assertRaises(ValueError):
            list(audit.windows(p))

    def test_rounding(self):
        self.assertEqual(audit.ratio(1, 2, (3, 5)), [200000, 666667])
        self.assertEqual(audit.ratio(0, 0, (1, 5)), [0, 0])
        with self.assertRaises(ValueError):
            audit.ratio(1, 2, (0, 5))


if __name__ == '__main__':
    unittest.main()
