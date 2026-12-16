"""No private input required to recompute the coverage of archived releases."""
from datetime import date, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'scripts/lc_phase1'
spec = importlib.util.spec_from_file_location('phase1_clock', LIB / 'release_clock.py')
clock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clock)


class ReleaseCalendarTests(unittest.TestCase):
    def setUp(self):
        self.index = clock.load()
        self.rows = clock.calendar(self.index)
        self.by_month = {r['month']:r for r in self.rows}

    def test_delayed_deflator_and_missing_periods(self):
        self.assertTrue(all(r['P'] is None or r['P'] > r['end'] for r in self.rows))
        self.assertEqual([r['month'] for r in self.rows[1:] if not r['M']],
                         ['2023-01','2023-02','2024-02','2024-03','2025-01','2025-02'])
        self.assertTrue(all(r['relative_PM'] <= r['M'] for r in self.rows if r['M']))
        self.assertEqual(self.by_month['2025-09']['P'], date(2025,10,15))

    def test_timely_releases_and_levels_are_distinct(self):
        self.assertEqual(self.by_month['2025-01']['timing'], 'before')
        self.assertEqual(self.by_month['2024-12']['timing'], 'on_last_day')
        self.assertIsNone(self.by_month['2025-01']['Q_late'])
        self.assertIsNone(self.by_month['2024-08']['Q_level'])
        self.assertIsNotNone(self.by_month['2024-08']['Q_rate'])
        self.assertEqual(sum(bool(r['Q_tonne']) for r in self.rows), 13)
        self.assertEqual(sum(bool(r['Q_level']) for r in self.rows), 20)

    def test_same_report_and_adjacent_months(self):
        for i, r in enumerate(self.rows):
            for f, label in [('QU','national'),('QU_route','by_route'),('Q_table','quantity')]:
                if r[f]:
                    s = self.index['weekly'][r[f+'_source']]
                    self.assertGreater(i, 0)
                    self.assertIn(r['month'], s[label])
                    self.assertIn(self.rows[i-1]['month'], s[label])
                    self.assertGreater(r[f], r['end'])
        self.assertEqual(self.by_month['2025-08']['QU_source'], 'TH250916')
        self.assertEqual(self.by_month['2025-08']['QU_route_source'], 'TH251014')
        self.assertNotEqual(self.by_month['2024-06']['QU_source'], 'TH2406')

    def test_rolling_cutoff_is_not_the_retrospective_count(self):
        eligible = []
        for r in self.rows:
            if not r['PQUM']:
                continue
            later = r['end'] + timedelta(days=1)
            limit = (later + timedelta(days=31)).replace(day=1)
            if r['PQUM'] < limit:
                eligible.append(r['month'])
        self.assertEqual(eligible, ['2023-09','2024-05','2025-08','2025-09'])
        for a,b in zip(self.rows, clock.calendar(self.index,7)):
            if a['PQUM']:
                self.assertTrue(a['PQUM'] <= b['PQUM'] <= a['PQUM']+timedelta(days=7))

    def test_evidence_and_hashes(self):
        proof = ROOT / 'docs/validation/lc_phase1_calendar_20261216.json'
        doc = json.loads(proof.read_text(encoding='utf8'))
        self.assertEqual(doc['calendar'], clock.evaluate(self.index))
        self.assertEqual(doc['historical_local']['independent_parser']['reports'], 10)
        for rel, digest in doc['sha256_lf'].items():
            got = hashlib.sha256((ROOT / rel).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            self.assertEqual(got, digest, rel)
