"""Synthetic route comparisons. No supplement archive is used by these tests."""
from datetime import date
from unittest import TestCase

from scripts.lc_evidence import dispatch_route_bridge as bridge


def rows(source, month, values, published=None):
    day = date.fromisoformat(month + '-01')
    pub = published or bridge.shift(day, 1).isoformat()
    routes = (bridge.CO, *bridge.ROUTES[1:]) if source == bridge.DY else bridge.ROUTES
    return [dict(source=source, date=month, metric=bridge.PREFIX + route, unit='吨', value=str(value),
                 published=pub, report_date=pub, sha256='' if source == bridge.DY else 'a' * 64)
            for route, value in zip(routes, values, strict=True)]


class RouteBridgeTests(TestCase):
    def test_display_intervals_and_relative_direction(self):
        a, b = bridge.TH, bridge.HC
        base = (100, 200, 60, 40)
        panel = bridge.load([
            *rows(a, '2020-01', base), *rows(b, '2020-01', (101, 200, 65, 40)),
            *rows(a, '2020-02', (110, 210, 60, 50)), *rows(b, '2020-02', (112, 240, 58, 39)),
        ])
        result = bridge.compare(panel, set())
        summary = bridge.summary(result)
        self.assertEqual(summary['levels'], dict(exact=2, rounding_compatible=1, separate=5))
        self.assertEqual(summary['direction'], dict(same=2, opposite=0, unresolved=2))
        self.assertEqual(summary['ratio_direction']['opposite'], 1)
        self.assertEqual(summary['change_before_next_open'], 0)
        self.assertEqual(summary['change_before_second_open'], 4)

    def test_alias_never_enters_pairs_and_gaps_are_never_filled(self):
        panel = bridge.load([
            *rows(bridge.HC, '2020-01', (100, 60, 40, 20)),
            *rows(bridge.HC, '2020-03', (101, 61, 41, 21)),
            *rows(bridge.DY, '2020-01', (100, 60, 40, 20)),
            *rows(bridge.DY, '2020-03', (101, 61, 41, 21)),
        ])
        result = bridge.compare(panel, set())
        self.assertEqual(len(result['levels']), 6)
        self.assertEqual(len(result['label_mismatches']), 2)
        self.assertFalse(result['changes'])
        self.assertFalse(any(r['all_pdf'] for r in result['levels']))

    def test_broken_published_increment_and_late_previous_version(self):
        late = '2020-04-01'
        panel = bridge.load([
            *rows(bridge.TH, '2020-01', (100, 80, 60, 40), late),
            *rows(bridge.HC, '2020-01', (100, 80, 60, 40)),
            *rows(bridge.TH, '2020-02', (105, 84, 65, 45)),
            *rows(bridge.HC, '2020-02', (110, 87, 63, 43)),
        ])
        broken = {(bridge.HC, date(2020, 2, 1), bridge.SP)}
        result = bridge.compare(panel, broken)
        summary = bridge.summary(result)
        self.assertEqual(summary['increment_conflicts'], 1)
        self.assertEqual(sum(summary['ratio_direction'].values()), 0)
        self.assertEqual(summary['change_before_second_open'], 0)
        self.assertTrue(all(row['marked_day'] == late for row in result['changes']))

    def test_unknown_units_wrong_route_and_duplicate_are_errors(self):
        source = rows(bridge.TH, '2020-01', (100, 80, 60, 40))
        with self.assertRaisesRegex(ValueError, 'physical LC tonnes'):
            bridge.load([dict(source[0], unit='万吨'), *source[1:]])
        with self.assertRaisesRegex(ValueError, 'Unrecognized original route'):
            bridge.load([dict(source[0], metric=bridge.PREFIX + bridge.CO), *source[1:]])
        with self.assertRaisesRegex(ValueError, 'Repeated source/month/route'):
            bridge.load([*source, source[0]])
