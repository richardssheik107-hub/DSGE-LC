"""Section 499 coverage, cutoffs and independent authorized replay."""

import csv
import sys
import unittest
from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

from scripts.lc_evidence import delivery_route as route
from scripts.lc_evidence.record import read


def costs(stat, available, pair, body=True, verified=False):
    return date.fromisoformat(stat), dict(available=date.fromisoformat(available),
                                          cost=pair, body=body, verified=verified)


class DeliveryRoute(unittest.TestCase):
    def test_ratio_direction_and_zero(self):
        self.assertEqual(route.direction((2, 1), (3, 2)), -1)
        self.assertEqual(route.direction((2, 1), (3, 1)), 1)
        self.assertEqual(route.direction((2, 1), (4, 2)), 0)
        with self.assertRaisesRegex(ValueError, 'Positive levels'):
            route.direction((0, 1), (4, 2))

    def test_excludes_same_day_release_old_month_and_single_route(self):
        panel = dict([
            costs('2026-08-30', '2026-09-01', (1, 1)),
            costs('2026-09-06', '2026-09-08', (1, 2), verified=True),
            costs('2026-09-13', '2026-09-14', (3, 2), verified=True),
            costs('2026-09-20', '2026-09-21', (2, 2), body=False),
            costs('2026-09-27', '2026-10-01', (2, 2)),
        ])
        self.assertEqual(route.cost_window('2026-10', panel), (1, True))
        self.assertIsNone(route.cost_window('2026-09', panel))

    def test_latest_gap_and_missing_prior_are_preserved(self):
        panel = dict([
            costs('2026-09-01', '2026-09-02', (3, 2)),
            costs('2026-09-08', '2026-09-09', (2, 2)),
            costs('2026-09-21', '2026-09-22', (4, 2)),
        ])
        self.assertIsNone(route.cost_window('2026-10', panel))
        panel.pop(date(2026, 9, 21))
        scored = route.summarize(panel, {'2026-10': (2, 1)}, {'2026-10'}, ['2026-10'])
        self.assertEqual(scored['counts']['missing_output'], 1)
        self.assertEqual(scored['same_source_output_and_utilization'], [])

    def test_public_aggregate(self):
        result = route.verify(read(route.OUT))['result']
        self.assertEqual(result['added_scored'], ['2026-11'])
        self.assertEqual(result['dual_body_dates'], {'baseline': 7, 'current': 9})
        self.assertEqual(result['tiers']['baseline']['counts']['same'], 2)
        self.assertEqual(result['tiers']['current']['counts']['same'], 3)
        for info in result['tiers'].values():
            self.assertEqual(info['counts']['opposite'], 0)
            self.assertFalse(info['first_seen_verified'])
            self.assertFalse(info['same_source_output_and_utilization'])


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def independent(study, version, public):
    archive = study / '数据归档_20261226'
    clocks = {r['source']: r['safe_day'] for r in table(archive / ('披露时点' + version) / 'clocks.csv')}
    snapshot = archive / ('归档' + version)
    outcome_file = study / '真实校准_20261225' / ('工艺延后' + version) / 'hc_secondary.csv'
    output = {r['month']: Fraction(int(r['sc_t']), int(r['mica_t'])) for r in table(outcome_file)}
    for tier, folder in [('baseline', 'baseline/08_surveys'), ('current', '10_surveys')]:
        survey = table(snapshot / folder / '分工艺即期成本利润.csv')
        dates = defaultdict(dict)
        for row in survey:
            if row['证据'] in ('网页正文', '已核对登录正文'):
                dates[row['统计日']][row['工艺']] = row
        ratios = {}
        for day, authors in dates.items():
            if set(authors) == {'锂辉石', '锂云母'}:
                sc, mica = (authors[key] for key in ('锂辉石', '锂云母'))
                ratios[day] = (Fraction(sc['成本元每吨']) / Fraction(mica['成本元每吨']),
                               max(clocks[sc['来源']], clocks[mica['来源']]))
        signs = []
        scored = []
        for month in route.PROTOCOL['targets']:
            cutoff = month + '-01'
            prior = (date.fromisoformat(cutoff) - timedelta(days=1)).isoformat()[:7]
            last = sorted((d for d, (_, vintage) in ratios.items() if d.startswith(prior) and vintage < cutoff),
                          reverse=True)[:2]
            if len(last) != 2 or date.fromisoformat(last[0]) - date.fromisoformat(last[1]) != timedelta(days=7):
                continue
            if month in output and prior in output:
                scored.append(month)
                signs.append((ratios[last[0]][0] - ratios[last[1]][0]) * (output[month] - output[prior]))
        expected = public['tiers'][tier]
        assert expected['scored'] == scored
        assert expected['counts']['same'] == sum(s > 0 for s in signs)
        assert expected['counts']['opposite'] == sum(s < 0 for s in signs)
        assert expected['counts']['flat'] == sum(s == 0 for s in signs)
    assert '2026-07' in output and '2026-08' in output


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--study':
        public = route.verify(read(route.OUT))['result']
        for version in ('A', 'B'):
            independent(Path(sys.argv[2]), version, public)
        print('Independent local directions and coverage agree for A and B.')
    else:
        unittest.main()
