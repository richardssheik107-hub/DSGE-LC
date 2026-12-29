"""National calendar checks against the annual notices and dated exception."""
from calendar import monthrange
from datetime import date
import unittest

from scripts.lc_evidence import dispatch_industry_days as cal


class IndustryDays(unittest.TestCase):
    def test_months_and_work(self):
        # Independent month counts from weekdays minus weekday holidays plus
        # weekend shifts. The 2020 extension removes the former Feb 1 shift.
        work = {
            2020: [17,20,22,22,19,21,23,21,23,17,21,23],
            2021: [20,17,23,22,19,21,22,22,22,17,22,23],
            2022: [21,16,23,21,20,21,21,23,21,18,22,22],
            2023: [18,20,23,20,21,21,21,23,20,19,22,21],
            2024: [22,18,21,22,21,19,23,22,21,19,21,22],
            2025: [19,19,21,22,19,20,23,21,23],
        }
        spring = {2020:(8,2), 2021:(0,7), 2022:(1,6), 2023:(7,0), 2024:(0,8), 2025:(4,4)}
        months = cal.build()
        expected = {}
        for year, counts in work.items():
            for i, total in enumerate(counts, 1):
                expected[f'{year}-{i:02}'] = dict(days=monthrange(year,i)[1], work=total,
                                                  spring=spring[year][i-1] if i <= 2 else 0)
        self.assertEqual(list(months), list(expected))
        for day in expected:
            with self.subTest(month=day):
                self.assertEqual(months[day], expected[day])

    def test_boundaries_and_nonmandatory_eve(self):
        off, shifts = cal._schedule(cal.read(cal.REG))
        self.assertTrue(set(off).isdisjoint(shifts))
        self.assertNotIn(date(2020,2,1), shifts)
        self.assertEqual(off[date(2020,2,1)], '春节')
        self.assertNotIn(date(2020,2,3), off)
        self.assertEqual(off[date(2022,12,31)], '元旦')
        self.assertEqual(off[date(2023,9,29)], off[date(2023,10,6)])
        self.assertTrue({date(2023,10,7), date(2023,10,8)} <= shifts)
        self.assertNotIn(date(2024,2,9), off)
        self.assertIn(date(2025,9,28), shifts)
        self.assertNotIn('2025-10', cal.build())

    def test_conflicting_days_fail_closed(self):
        spec = cal.read(cal.REG)
        spec['amendment']['cancel_work'] = []
        with self.assertRaisesRegex(ValueError, 'extension'):
            cal._schedule(spec)
        spec = cal.read(cal.REG)
        spec['annual'][-1]['events'][1].append('2025-02-01')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            cal._schedule(spec)


if __name__ == '__main__':
    unittest.main()
