"""#508 portable checks and local vertex enumeration across the two signed copies."""

from collections import Counter
from csv import DictReader
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

from scripts.lc_evidence import delivery_capacity as capacity
from scripts.lc_evidence.record import months, read


def corners(sc, mica, half):
    ratios = [(sc+b-a)/(mica+c-b) for a, b, c in product((-half, half), repeat=3)]
    return min(ratios), max(ratios)


def orientation(old, new):
    return 'rise' if old[1] < new[0] else 'fall' if new[1] < old[0] else 'undetermined'


class CapacityTest(unittest.TestCase):
    def test_touching_boundary_moves_both_layers(self):
        self.assertEqual(corners(F(10), F(20), F(1)), (F(8, 22), F(12, 18)))

    def test_constant_levels_can_fail_without_adjacent_rejection(self):
        def level(lo, hi):
            fixed = (F(1), F(1))
            return dict(capacity=(F(lo), F(hi)), load=fixed, output=(F(2), F(4)), reported_rate=fixed)

        calendar = ['2026-01', '2026-02', '2026-03']
        points = dict(zip(calendar, [level(1, 2), level(2, 3), level(3, 4)], strict=True))
        result = capacity.summarize(points, calendar)
        self.assertFalse(result['fixed_relative_capacity'])
        self.assertTrue(result['fixed_relative_load'])
        self.assertEqual(result['directions']['capacity']['undetermined'], 2)
        self.assertEqual(result['both_changes_required'], 0)

    def test_public_coverage_and_conservative_sensitivity(self):
        receipt = capacity.verify(read(capacity.OUT))
        for method in capacity.METHODS:
            sample = receipt['result'][method]
            for window in sample.values():
                self.assertFalse(window['fixed_relative_capacity'])
                self.assertFalse(window['fixed_relative_load'])
        main = receipt['result']['shared_axis']['main']
        wider = receipt['result']['rectangle']['main']
        self.assertEqual((main['levels'], main['changes']), (21, 20))
        self.assertEqual(main['both_changes_required'], 2)
        self.assertEqual(wider['both_changes_required'], 0)
        self.assertEqual(main['reported_rate_level_compatible'], 21)
        self.assertEqual(main['reported_rate_change_compatible'], 20)


def load_table(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return {x['month']: x for x in DictReader(file)}


def independent(study, version, expected):
    folder = study / '供给扩张_20261225/同源口径A' / {'A': '核验', 'B': '试算02'}[version]
    bars = load_table(folder / 'stack.csv')
    history = study / '真实校准_20261225' / ('工艺' + version)
    survey = load_table(history / 'routes.csv')
    axis = F(180000)
    half = max(axis * abs(F(row[k+side])-F(row[k])) / (axis+F(row[k+side])) / 2
               for row in bars.values() for k in ('sc', 'mica') for side in ('_low', '_high'))
    for method in ('shared_axis', 'rectangle'):
        for name, bounds in capacity.PLAN['windows'].items():
            levels = []
            for month in months(*bounds):
                c, q = bars[month], survey[month]
                if method == 'shared_axis':
                    k = corners(F(c['sc']), F(c['mica']), half)
                else:
                    k = F(c['sc_low'])/F(c['mica_high']), F(c['sc_high'])/F(c['mica_low'])
                flow = F(2*int(q['sc_t'])-1, 2*int(q['mica_t'])+1), F(2*int(q['sc_t'])+1, 2*int(q['mica_t'])-1)
                rates = (F(2*int(q['sc_pct'])-1, 2*int(q['mica_pct'])+1),
                         F(2*int(q['sc_pct'])+1, 2*int(q['mica_pct'])-1))
                levels.append(dict(capacity=k, load=(flow[0]/k[1], flow[1]/k[0]), output=flow, reported_rate=rates))
            result = expected[method][name]
            for key in ('capacity', 'load'):
                d = [item[key] for item in levels]
                constant = all(orientation(a, b) == 'undetermined' for a, b in combinations(d, 2))
                assert constant == result['fixed_relative_'+key]
            for key, saved in result['directions'].items():
                flags = Counter(orientation(a[key], b[key]) for a, b in zip(levels, levels[1:]))
                assert flags == Counter(saved)
            assert sum(orientation(x['load'], x['reported_rate']) == 'undetermined' for x in levels) == result['reported_rate_level_compatible']
            both = 0
            matching = 0
            for old, new in zip(levels, levels[1:]):
                both += all(orientation(old[k], new[k]) != 'undetermined' for k in ('capacity', 'load'))
                load, printed = [sorted(v/u for u,v in product(old[k], new[k])) for k in ('load', 'reported_rate')]
                matching += max(load[0], printed[0]) <= min(load[-1], printed[-1])
            assert both == result['both_changes_required']
            assert matching == result['reported_rate_change_compatible']


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--study':
        public = capacity.verify(read(capacity.OUT))['result']
        for version in ('A', 'B'):
            independent(Path(sys.argv[2]), version, public)
        print('Independent shared-boundary vertices and interval comparisons agree for A and B.')
    else:
        unittest.main()
