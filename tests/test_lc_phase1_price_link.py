"""Observation-sensitivity regressions. No market prices or realized cost paths."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT/'scripts/lc_phase1'
VALID = ROOT/'docs/validation'


class PriceLinkTests(unittest.TestCase):
    def test_link_and_lag_never_shift_future_prices_backward(self):
        code = """
from price_link import *
m=np.zeros((J+H*K,D))
m[:H,:H]=np.eye(H)
m[H:2*H]=.001*error_change(6)
m[J:,1]=1.
f=linked_matrix(m,'substitution','same_quote',1,.001,1.)
assert not f[H].any() and not f[2*H].any()
assert np.allclose(f[H+1:2*H,:],m[:H-1]+.001*error_change(6)[1:])
assert np.array_equal(f[3*H:],m[3*H:])
a,_=schedules_for(1,load())
assert not any(H in z or 2*H in z for scheduled in a.values() for z in scheduled)
assert abs(zero_crossing(DESIGN['grid'],[.25-x*x for x in DESIGN['grid']])[2]-.5)<1e-12
assert zero_crossing(DESIGN['grid'],[-1]*5)[3]=='no_positive_start'
assert zero_crossing(DESIGN['grid'],[1]*5)[3]=='positive_through_one'
"""
        subprocess.run([sys.executable,'-B','-X','utf8','-c',code],check=True,cwd=LIB,timeout=60)

    def test_known_and_unmodeled_feedback(self):
        with (VALID/'lc_phase1_link_scores_20261216.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),1920)
        self.assertTrue(any(float(r['fixed_gain'])<-.01 for r in rows))
        for r in rows:
            gain=float(r['informed_gain'])
            self.assertGreaterEqual(gain,-1.e-9)
            self.assertAlmostEqual(gain-float(r['fixed_gain']),float(r['excess_error']),places=11)
            if (r['form']=='substitution' and r['price']=='same_quote'
                    and float(r['gamma'])==1 and r['plan']=='PQM_round'):
                self.assertAlmostEqual(gain,0.,places=10)

    def test_fingerprints(self):
        doc=json.loads((VALID/'lc_phase1_link_20261216.json').read_text(encoding='utf8'))
        for rel,digest in doc['sha256_lf'].items():
            data=(ROOT/rel).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(data).hexdigest(),digest,rel)
        self.assertEqual(doc['public_run']['mc_checks'],192)
        self.assertLess(doc['public_run']['simulation_max_z'],7)
        self.assertFalse(doc['public_run']['inputs_from_empirical_series'])
        self.assertFalse(doc['public_run']['nonlinear_gate_passed'])
