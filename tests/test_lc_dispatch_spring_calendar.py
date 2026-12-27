"""#624. Synthetic signed-cell shapes, no market archive."""
from decimal import Decimal
import json
import unittest

from scripts.lc_evidence import dispatch_spring_calendar as cal


def example():
    p, s = {}, {}
    for year in (2025, 2026):
        dates = cal.months(f'{year-1}-10', f'{year}-05')
        for j, d in enumerate(dates[:-1]):
            s[d] = dict(mysteel=str(100+3*j), published=dates[j+1]+'-05 10:00', stock_url='I'+d)
            if j:
                p[d] = dict(forecast=d+'-02 12:00', release=dates[j+1]+'-02 12:00',
                            plan_source='P'+d, report_source='P'+dates[j+1], direct='1',
                            prior='100', prior_half='0.5', planned='99' if j in (3,4) else '100',
                            reported='100', actual_half='0.5', plan_half='0.1', flags='')
    return p, s


class SpringCalendar(unittest.TestCase):
    def test_chronology_replay_and_retrospective_plan_timing(self):
        p, s = example()
        p['2025-02']['flags'] = 'expanded'
        p['2026-01']['forecast'] = p['2025-12']['release'] = '2025-12-31 20:00'
        a = cal.evaluate(p, s, 'A')
        self.assertEqual(a, cal.evaluate(p, s, 'B'))
        self.assertEqual([r['days'] for r in a['windows']], [61,59,61]*2)
        self.assertFalse(a['cells']['2025-04']['original_target'])
        self.assertEqual(a['windows'][4]['plans_both_published'], '2026-02-02 12:00')
        counts = cal.summary(a)
        self.assertEqual(counts['coverage']['original_targets'], 11)
        self.assertEqual(counts['coverage']['adjacent_comparisons'], 4)
        self.assertEqual(counts['coverage']['expansion'], 1)
        self.assertEqual(counts['coverage']['plan_before_month'], 1)
        self.assertEqual(counts['adjacent_directions']['plan']['strict_reversals'], 4)
        self.assertEqual(counts['january_february_minus_neighbors']['plan']['total']['down'], 4)
        self.assertEqual(counts['january_february_minus_neighbors']['plan']['daily']['up'], 4)
        self.assertEqual(counts['adjacent_directions']['output']['total']['unresolved'], 4)
        self.assertNotIn('2025', json.dumps(counts, allow_nan=False))

    def test_shared_stocks_cancel_inside_each_window(self):
        p, s = example()
        s['2025-01']['mysteel'] = '850'
        a = cal.evaluate(p, s, 'A')
        w = a['windows'][1]['tonnes']
        self.assertEqual(Decimal(w['opening']['value']), 106)
        self.assertEqual(Decimal(w['closing']['value']), 112)
        self.assertEqual(Decimal(w['stock_change']['value']), 6)
        self.assertEqual(Decimal(w['net_exit']['value']), 194)
        self.assertEqual(Decimal(w['net_exit']['half']), 2)
        # Shared December end has coefficient two in the change of net exits.
        r = a['comparisons'][0]['changes']['net_exit']['total']
        self.assertEqual(Decimal(r['half']), 4)
        self.assertEqual(r['direction'], 'unresolved')
        del s['2025-01']
        self.assertEqual(cal.evaluate(p, s, 'A')['windows'][1]['tonnes'], w)

    def test_no_moving_endpoints_or_filling_missing_metrics(self):
        p, s = example()
        del s['2025-02']
        del p['2026-01']['planned']
        a = cal.evaluate(p, s, 'A')
        self.assertEqual(a, cal.evaluate(p, s, 'B'))
        self.assertIsNone(a['windows'][1]['tonnes']['net_exit'])
        self.assertIsNone(a['windows'][2]['tonnes']['opening'])
        self.assertIsNone(a['windows'][4]['plans_both_published'])
        stats = cal.summary(a)['adjacent_directions']
        self.assertEqual(stats['plan']['total']['missing'], 2)
        self.assertEqual(stats['net_exit']['daily']['missing'], 2)
        self.assertEqual(stats['output']['total']['missing'], 0)

    def test_invalid_timing_and_disconnected_bulletins(self):
        for field, value in [('forecast','2026-03-01 01:00'), ('prior','101'),
                             ('plan_source','other'), ('actual_half','0'), ('direct','0')]:
            p, s = example()
            p['2026-02'][field] = value
            with self.assertRaises(ValueError):
                cal.evaluate(p, s, 'A')
