from pathlib import Path
import unittest
from scripts.lc_evidence import delivery_replicate as runner
from scripts.lc_evidence.record import ROOT, read, check_hashes


class Replication(unittest.TestCase):
    def test_stages(self):
        for stage in ('closure','panels','previous','measurements','leaves','anchors','depth'):
            rows = list(runner.commands(stage,Path('licensed'),Path('private')))
            self.assertTrue(rows)
            for k,*args in rows:
                self.assertTrue((ROOT/'scripts/lc_evidence'/f'delivery_{k}.py').is_file(),k)
                self.assertNotIn('--public',args)

    def test_dated_counts(self):
        for family in (489,495):
            r = read(ROOT/f'docs/validation/lc_evidence_delivery_history_baselines_{family}_20261226.json')
            self.assertEqual((r['family'],r['id']),(family,'531b'))
            check_hashes(r,[ROOT/k for k in r['sha256_lf']])
            self.assertEqual(len(r['panels']),4)
            self.assertEqual(r['preceding_checks']['complete_cases'],104)
            self.assertEqual(r['preceding_checks']['assigned_plan_exclusions'],104 if family==489 else 0)
            for p in r['panels'].values():
                self.assertEqual(p['reset']['n'],22)
                self.assertEqual(p['ordinary_pairs']['n'],18)
                for z in p['reset']['output_measures'].values():
                    self.assertLessEqual(z['joint_price_output_match'],min(z['output_match'],p['reset']['price_match']))
