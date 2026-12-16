"""Calendar, rounding, no look-ahead and integrity of the synthetic reference run."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'scripts/lc_phase1'
VALID = ROOT / 'docs/validation'


def invoke(code):
    subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', 'from release_signal import *\n'+code],
                   cwd=LIB, check=True, timeout=60)


class DatedSignals(unittest.TestCase):
    def test_no_anticipation(self):
        invoke("""
s, meta = build_schedules(load())
assert len(s)==66
for k, sets in s.items():
    for t, ids in enumerate(sets,1):
        assert all(j%H<t for j in ids)
        assert len(set(ids))==len(ids)
        if k[1]=='0' and k[2]!='legacy':
            assert all(j%H<t-1 for j in ids)
        for j in ids:
            if j//H==2:
                assert j%H not in ids and H+j%H not in ids
assert s[0,'15','PQM_round_R']==s[0,'15','PQM_round']
assert s[0,'5','PQM_round_R']!=s[0,'5','PQM_round']
""")

    def test_signed_percent_prints(self):
        invoke("""
x=np.array([.004,.006,.0006,.00006,-.006,-.004])
g=printed_change(x, [0,0,1,2,0,0])
assert np.allclose(g,[0,.01,.001,.0001,-.01,0])
assert np.all(g==-printed_change(-x,[0,0,1,2,0,0]))
""")

    def test_reference_scores_and_inputs(self):
        proof = json.loads((VALID/'lc_phase1_signal_20261216.json').read_text(encoding='utf8'))
        for rel,h in proof['sha256_lf'].items():
            b = (ROOT/rel).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(b).hexdigest(),h,rel)
        a = proof['public_run']
        self.assertFalse(a['used_market_levels'] or a['estimated_industry_parameters'] or a['nonlinear_gate_passed'])
        self.assertLess(a['max_legacy_gap'], 1.e-9)
        self.assertEqual(a['target_dates'], 34)
        with (VALID/'lc_phase1_signal_scores_20261216.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),a['n_scores'])
        self.assertEqual(len(set((r['hold'],r['cutoff'],r['plan'],r['target']) for r in rows)),len(rows))
        for r in rows:
            if r['cutoff']=='0' and r['plan']!='legacy' and r['target']=='e_m':
                self.assertEqual(float(r['eval_score']), 0.)
            if r['rounded']=='True':
                self.assertEqual(r['exact_continuous'],'')
        self.assertTrue(any(float(r['eval_score'])<0 for r in rows))
