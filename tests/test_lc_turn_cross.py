"""The fixed-state comparison must refer to the candidate actually replayed."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import turn_cross as cross, turn_replay_report as report
from scripts.lc_evidence.record import read


class Precision(unittest.TestCase):
    def test_comparison(self):
        x = cross.validate(read(cross.OUT))
        v = report.validate(read(report.OUT))
        self.assertEqual(x['D'],v['weights'])
        self.assertEqual(x['C'],v['original'])
        self.assertEqual(sum(r['failed_C'] for r in v['events']),len(x['data']))
        for y in x['data']:
            z = next(r for r in v['events'] if (r['arm'],r['event'])==(y['arm'],y['event']))
            self.assertLessEqual(y['D_peak'],z['peak_D']+2e-13)
            self.assertLessEqual(y['C_peak'],z['peak_C']+2e-13)
            self.assertAlmostEqual(y['DD']-y['CC'],y['state']+y['rule'],15)

    def test_tamper(self):
        rec = read(cross.OUT)
        for k in ('rule','state','CC_gap','DD_gap'):
            other = deepcopy(rec)
            other['data'][1][k] += 1e-8
            with self.assertRaises(ValueError):
                cross.validate(other)
        rec['data'].pop()
        with self.assertRaises(ValueError):
            cross.validate(rec)
