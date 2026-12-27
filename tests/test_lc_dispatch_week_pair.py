"""Calendar support and direction-only tests. Synthetic levels, no survey files."""
from datetime import date, timedelta
import unittest

from scripts.lc_evidence import dispatch_week_pair as wk


def panel(n=6, missing=(), retrospective=()):
    steel, smm = [], []
    for j in range(n):
        day = date(2026, 9, 2) + timedelta(weeks=j)
        # The two trade series alternate in opposite directions. SMM cathode
        # declines while its sum with cells/other rises. Upstream is flat on one side.
        if j not in missing:
            parts = (30, 20+j%2, 10+j)
            for key, value in zip(wk.STEEL, (sum(parts), *parts), strict=True):
                steel.append(dict(date=day.isoformat(), unit='吨', status='existing',
                                  metric=key, value=str(value)))
        parts = (60+j, 40-j%2, 25-j, 10+2*j)
        for key, value in zip(wk.SMM, (sum(parts), *parts), strict=True):
            smm.append(dict(date=(day+wk.DAY).isoformat(), unit='t', metric=key,
                            value=str(value), quality=wk.BACK if j in retrospective else 'secondary_report'))
    return steel, smm


class WeekPairTest(unittest.TestCase):
    def test_timing_contrasts_use_one_fixed_wednesday_roster(self):
        summary, rows = wk.analyze(*panel())
        self.assertEqual(summary['include'], summary['exclude'])
        entry = summary['exclude']
        self.assertEqual((entry['levels'], entry['adjacent'], entry['common']), (6, 5, 3))
        for name, shift in wk.SHIFTS.items():
            table = entry['matched'][name]
            self.assertEqual(table['trade']['same' if shift else 'opposite'], 3)
            self.assertEqual(table['upstream']['flat'], 3)
            self.assertEqual(table['downstream']['same'], 3)
            self.assertTrue(all(sum(counts.values()) == 3 for counts in table.values()))
            subset = [r for r in rows if r['alignment'] == name and not r['keep_retrospective']]
            self.assertEqual({r['wednesday'] for r in subset}, {'2026-09-16', '2026-09-23', '2026-09-30'})
            for row in subset:
                self.assertEqual(date.fromisoformat(row['thursday'])-date.fromisoformat(row['wednesday']),
                                 timedelta(days=1+7*shift))
                self.assertTrue({row['steel'], row['smm']} <= {-1, 0, 1})

    def test_no_pair_over_holiday_or_with_too_short_a_run(self):
        result, rows = wk.analyze(*panel(8, missing=(3,)))
        self.assertEqual(result['include']['adjacent'], 5)
        self.assertEqual(result['include']['common'], 1)
        self.assertEqual({r['wednesday'] for r in rows}, {'2026-10-14'})
        result, rows = wk.analyze(*panel(7, missing=(3,)))
        self.assertEqual(result['include']['common'], 0)
        self.assertEqual(rows, [])

    def test_retrospective_removal_precedes_differences_and_alignment(self):
        result, _ = wk.analyze(*panel(8, retrospective=(3,)))
        self.assertEqual([result[k]['adjacent'] for k in ('exclude', 'include')], [5, 7])
        self.assertEqual([result[k]['common'] for k in ('exclude', 'include')], [1, 5])
        result, _ = wk.analyze(*panel(6, retrospective=(0,)))
        self.assertEqual([result[k]['common'] for k in ('exclude', 'include')], [2, 3])

    def test_survey_scale_and_input_order_do_not_affect_directions(self):
        steel, smm = panel()
        expected = wk.analyze(steel, smm)
        for row in smm:
            row['value'] = str(17*int(row['value']))
        self.assertEqual(wk.analyze(steel[::-1], smm[::-1]), expected)
        self.assertEqual(wk.compare(0, 0), 'flat')

    def test_bad_labels_components_and_inconsistent_issue_status(self):
        for field, bad in (('date', '2026-09-02'), ('quality', wk.BACK),
                           ('unit', 'kg'), ('value', 'NaN'), ('value', '25')):
            steel, smm = panel()
            smm[0][field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                wk.analyze(steel, smm)
        steel, smm = panel()
        for rows in (steel[:-1], steel + [steel[0]]):
            with self.assertRaises(ValueError):
                wk.analyze(rows, smm)
