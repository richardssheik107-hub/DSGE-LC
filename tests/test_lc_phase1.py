"""Portable tests only. No licensed workbooks, source archive or user home directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'scripts' / 'lc_phase1'
PROOF = ROOT / 'docs/validation/lc_phase1_synthetic_20261216.json'

def invoke(code):
    subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', code],
                   cwd=LIB, check=True, timeout=90)

class PhaseOneTests(unittest.TestCase):
    def test_registry_distinguishes_empty_replies_from_observations(self):
        result = subprocess.check_output(
            [sys.executable, '-B', str(LIB / 'run_observations.py')], cwd=ROOT)
        summary = json.loads(result)
        self.assertEqual(summary['nbs_issues'], 102)
        self.assertEqual(summary['empty_API_replies'], 2)
        self.assertFalse(summary['raw_files_verified'])

    def test_fingerprints_and_non_acceptance(self):
        record = json.loads(PROOF.read_text(encoding='utf8'))
        for rel, target in record['sha256_lf'].items():
            source = (ROOT / rel).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(source).hexdigest(), target, rel)
        audit = record['public_replay']
        self.assertFalse(audit['nonlinear_gate_passed'])
        self.assertEqual(audit['nonlinear_threshold'], 1.e-8)
        self.assertEqual(audit['linear']['strict_fail'], audit['linear']['n_state'])
        self.assertLess(audit['projection']['max_gap'], 1.e-12)
        self.assertFalse(audit['used_observed_prices'])
        self.assertFalse(audit['changed_defaults'])

    def test_calendar_is_not_compressed(self):
        invoke("""
from run_synthetic import calendar,Path
from common import REPO
a=calendar(REPO)
assert len(a)==35 and a.complete.sum()==32 and a.complete_change.sum()==28
assert not a.loc[a.month.isin(['2023-01','2023-02','2024-02','2024-03','2025-01','2025-02']),'complete_change'].any()
""")

    def test_covariance_of_signed_innovations(self):
        invoke("""
from probe_moments import np,T,J,MOM,val
v=np.zeros((5,T,J))
v[0,:,0]=1.
v[1,:,0]=-2.
v[2,:,1]=1.
out=dict(zip((x[0] for x in MOM),val(v)))
assert out['PQ_0']==-2 and out['PU_0']==0 and out['QP_3']==-2
""")

    def test_lagged_material_observation(self):
        invoke("""
from distinguish import D,T,prepare,np
v={'M':np.eye(T,D)}
valid=np.ones(T,dtype=bool)
valid[[0,2,3,15,16,26,27]]=False
a,dates,labels=prepare(v,{'M':v['M']},'M',0,0,'full',1,valid)
assert list(dates)==list(np.flatnonzero(valid)+1)
assert a.shape==(28,D) and dates[-1]==T
assert np.all(a[:,T:]==0) and np.all(labels=='M')
""")

if __name__ == '__main__':
    unittest.main()
