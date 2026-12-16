"""Regression tests for finite positive-risk polynomial diagnostics."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'scripts/lc_phase1'


def isolated(code):
    subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', 'from higher_order import *\n' + code],
                   check=True, cwd=LIB, timeout=90)


class ExpansionTests(unittest.TestCase):
    def test_vector_polynomial_and_exact_innovation_average(self):
        isolated("""
rng = np.random.default_rng(61801)
for k in range(1,5):
    x = symmetrize(rng.normal(size=(2,)+(4,)*k))
    pts = stencils(4,k)[0].astype(float)
    y = polynomial(condense(x),pts,k)
    assert np.max(abs(polarize(y,4,k)-x)) < 3e-13
    t = rng.normal(size=(4,4))*.1
    t[-1] = [0,0,0,1]
    eps = np.array([(*e,0.) for e in product((-.3,.3),repeat=3)])
    exact = np.mean([push(x,t+np.outer(e,np.eye(4)[-1])) for e in eps],axis=0)
    assert np.max(abs(push(x,t)+mean_push(x,t,eps)-exact)) < 3e-14
    b, d = np.eye(2), np.diag([-.85,.13])
    w, gap = solve_coefficients(x,b,d,t,eps)
    condition = x+w+np.mean([push(w,t+np.outer(e,np.eye(4)[-1]),d) for e in eps],axis=0)
    assert max(gap,np.max(abs(condition))) < 5e-13
""")

    def test_second_order_uses_higher_pricing_conditions(self):
        isolated("""
from check_higher_order import stability
a = Expansion()
m = a.policy
co = a.extend()
assert co['sylvester'] < 1e-12 and co['max_hedge_coef'] > 1.e-5
assert abs(a.extract(2)[0]).max() < 1e-11
assert abs(a.extract(1,h=True)[0]).max() < 1e-10
assert stability(m)<=DESIGN['spectral_radius_limit']
s = m.unpack_state(m.base)
d = m.audit(None,s)
assert d['passed'] and d['branch_count']==16 and d['diagnostics']['variance_future_spot'] > 0.
n = at_scale(m,.01)
p = Expansion(.01)
p.extend()
assert np.max(abs(p.policy.real[1]-n.real[1]))<2e-9
assert np.max(abs(p.policy.hedges[0]-n.hedges[0]))<2e-9
""")

    def test_design_replays_existing_states_and_uses_identical_rules(self):
        isolated("""
from check_higher_order import states
from model.dsge.state import next_state
from model.dsge.shocks import kernel
a = Expansion()
m = a.policy
a.extend()
stream = list(states(m))
assert len(stream)==2839
assert sum(r[0]=='child' for r in stream)==1792
first = next(r for r in stream if r[0]=='fresh_path')
children = [r for r in stream if r[0]=='child' and r[1]==first[1] and r[2]==0]
assert len(children)==16
s = first[-1]
for r,(pr,eps) in zip(children, kernel(m.p),strict=True):
    direct = next_state(s,m.choice(None,s),eps,m.p)
    assert np.max(abs(m.pack_state(r[-1])-m.pack_state(direct))) < 1e-14
    assert m.choice(None,r[-1]).spot == m.choice(None,direct).spot
""")

    def test_provenance_of_checked_runs(self):
        isolated("""
from check_higher_order import TOL
doc=json.loads((ROOT/'docs/validation/lc_phase1_expansion_20261216.json').read_text(encoding='utf8'))
assert doc['build']['sha256_lf']==source_hashes()
data=(ROOT/'scripts/lc_phase1/verify_expansion.py').read_bytes().replace(b'\\r\\n',b'\\n')
assert hashlib.sha256(data).hexdigest()==doc['verifier_sha256_lf']
assert doc['checks']['0.001']['sampled_gate'] and not doc['checks']['0.01']['sampled_gate']
assert TOL==1.e-8
assert set(doc['checks'])=={'0.001','0.01'}
for name,report in doc['checks'].items():
    assert report['policy_sha256']==doc['build']['files'][name]['sha256']
    assert sum(g['n'] for g in report['groups'].values())==2839
    assert sum(g['failed'] for g in report['groups'].values())==report['failed']
    assert report['sampled_gate']==(report['failed']==0 and report['positive_slacks']
                                   and report['spectral_radius']<=DESIGN['spectral_radius_limit'])
    assert report['peak']==max(g['max_abs'] or 0 for g in report['groups'].values())
    assert not report['invariant_domain_proved'] and not report['empirical_parameters_estimated']
""")
