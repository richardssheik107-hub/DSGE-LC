"""Synthetic Wednesday calendars only. No local survey archive required."""
from datetime import date
import unittest

from scripts.lc_evidence import dispatch_month_steel as steel


def panel(start, changes, missing=()):
    rows = []
    plant, materials = 400, 250
    for j, (a, b) in enumerate([(0, 0), *changes]):
        plant += a
        materials += b
        if j in missing:
            continue
        day = start + j*steel.WEEK
        amounts = (plant+materials+10, plant, 10, materials)
        for field, value in zip(steel.weekly.STEEL, amounts, strict=True):
            rows.append(dict(date=day.isoformat(), metric=field, unit='吨',
                             status='new', value=str(value)))
    return rows


class SteelMonth(unittest.TestCase):
    def test_month_crossing_does_not_reassign_the_anchor(self):
        rows = panel(date(2026, 1, 21), [(4, -5), (-3, 6), (8, -4), (4, -5)])
        summary, detail = steel.analyze(rows)
        first = summary['guarded']['common']['first']
        self.assertEqual(first['calendar'], first['n'])
        self.assertEqual(first['n'], 1)
        self.assertEqual(first['same']['salt_down_materials_up'], 1)
        self.assertEqual(first['prior']['both_down'], 1)
        self.assertEqual(first['following']['both_down'], 1)
        self.assertEqual(summary['guarded']['all']['other']['same']['salt_up_materials_down'], 3)
        self.assertEqual([e['ending'] for e in detail if e['first']], ['2026-02-04'])
        self.assertEqual(steel.analyze(rows[::-1]), (summary, detail))

    def test_no_replacement_for_a_missing_first_wednesday(self):
        rows = panel(date(2026, 9, 23), [(-4, 5)]*6, missing=(2,))
        summary, details = steel.analyze(rows)
        self.assertTrue(summary['holiday_missing'])
        self.assertEqual((summary['missing_first'], summary['holiday_affected']), (1, 2))
        self.assertEqual(summary['guarded']['all']['first']['n'], 1)  # November only
        self.assertEqual(summary['guarded']['all']['first']['calendar'], 2)
        self.assertIsNone(details[1]['same'])
        self.assertIsNone(details[2]['same'])
        self.assertFalse(details[3]['first'])
        self.assertEqual(details[3]['same'], 'salt_down_materials_up')

    def test_one_sided_and_two_sided_controls_have_exact_shared_denominators(self):
        rows = panel(date(2026, 5, 6), [(5, 3)]*8, missing=(4,))
        summary, _ = steel.analyze(rows)
        for arm, expected in zip(steel.SUPPORTS, (6, 4, 4, 2), strict=True):
            groups = summary['guarded'][arm]
            self.assertEqual(sum(g['n'] for g in groups.values()), expected)
            for g in groups.values():
                for k in steel.SUPPORTS[arm]:
                    self.assertEqual(g['n'], sum(g[k].values()))
                    self.assertEqual(g['n'], g[k]['both_up'])

    def test_one_tonne_touch_and_zero_stay_in_the_count(self):
        rows = panel(date(2026, 2, 25), [(-1, 2), (0, -4), (3, -1)])
        summary, _ = steel.analyze(rows)
        self.assertFalse(summary['exact_signs_equal'])
        self.assertEqual(summary['guarded']['common']['other']['same']['unresolved'], 1)
        self.assertEqual(summary['guarded']['all']['first']['same']['unresolved'], 1)
        self.assertEqual(summary['direct']['all']['first']['same']['salt_down_materials_up'], 1)

    def test_screen_removes_all_endpoints_in_either_window(self):
        rows = panel(date(2026, 8, 19), [(-10, 4)]*6)
        summary, _ = steel.analyze(rows)
        # August 26 and September 9 affect four adjacent weekly pairs in total.
        for scope, n in (('all', 2), ('common', 0)):
            groups = summary['screened'][scope]
            self.assertEqual(sum(g['n'] for g in groups.values()), n)
            self.assertEqual(sum(g['calendar'] for g in groups.values()), 6)

    def test_reject_missing_components_and_inserted_estimates(self):
        rows = panel(date(2026, 8, 12), [(3, 6)])
        with self.assertRaises(ValueError):
            steel.analyze(rows[:-1])
        rows[-1]['status'] = 'derived'
        with self.assertRaises(ValueError):
            steel.analyze(rows)
