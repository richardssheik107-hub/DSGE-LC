"""Independent guards on the numerical change of variables and prior-state replay."""

import subprocess
import sys
import unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "scripts/lc_phase1"


def check(code):
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-c",
            "from solve_settled import *\nfrom check_settled import *\n" + code,
        ],
        check=True,
        cwd=LIB,
        timeout=120,
    )


class SettlementNumerics(unittest.TestCase):
    def test_algebra_by_explicit_branch_evaluation(self):
        check("""
from itertools import product
from higher_order import polynomial
rng=np.random.default_rng(1511)
t=np.eye(14)
t[:-1,:-1]=rng.normal(size=(13,13))*.12
z=rng.uniform(-.4,.4,(5,14))
shock=np.r_[.4,.45,.5,np.zeros(11)]
for k in [2,3,4]:
    x=rng.normal(size=(2,len(js.indices(k))))
    y=js.transform(x,t,k)+js.expected_extra(x,t,shock,k)
    direct=sum(polynomial(x,z@t.T+np.outer(z[:,-1],shock*np.r_[eps,np.zeros(11)]),k)
               for eps in product((-1.,1.),repeat=3))/8.
    assert np.max(abs(polynomial(y,z,k)-direct)) < 1.e-12
    a=np.diag([.35,-.88])
    value,gap=js.solve(x,np.eye(2),a,t,shock,k)
    assert gap < 1.e-11
    observed=polynomial(value+x,z,k)
    expected=-sum(polynomial(value,z@t.T+np.outer(z[:,-1],shock*np.r_[eps,np.zeros(11)]),k)@a.T
                for eps in product((-1.,1.),repeat=3))/8.
    assert np.max(abs(observed-expected))<1.e-11
v=js.variables(6)
a=(1.4+v[0]-v[1])**(-2)
b=(1.4+v[0]-v[1])**2
assert max(abs((a*b-1).v))<1.e-12
""")

    def test_independent_complex_expansion_in_physical_coordinates(self):
        check("""
from higher_order import polynomial
full=Expansion(.01,radius=.5,points=14)
jets=Jets()
for _ in range(2):
    full.extend()
    jets.extend()
m=jets.policy
raw=full.policy
rng=np.random.default_rng(17519)
u=rng.uniform(-.2,.2,(8,m.dim))
u[:,-1]=.1
# Common domain: inverse effective capacity transformed back to physical
# quantities, prior positions equal to leading holdings, no change to F(-1).
for k in [1,2,3]:
    y=np.zeros((len(u),m.npositive))
    hedge=np.zeros((len(u),2))
    for a in np.arange(16)*2*np.pi/16:
        t=np.exp(1j*a)
        x=np.broadcast_to(m.base,(len(u),m.ns)).astype(complex,copy=True)
        x[:,KEEP]+=t*u[:,:-1]*m.widths[KEEP]
        x[:,6]=m.k0/(1.-t*u[:,5]*m.widths[6]/m.k0)-x[:,9:11]@m.p.ramp_weights
        z=np.column_stack(((x-raw.base)/raw.widths,t*u[:,-1]))
        r,h=raw.predict(z)
        y+=((r/raw.positive_anchor-1.)/t**k).real/16
        hedge+=((h-raw.base[raw.hslice])/t**k).real/16
    assert np.max(abs(polynomial(m.real[k-1],u,k)-y))<2.e-10
    if k<3:
        assert np.max(abs(polynomial(m.hedges[k-1],u,k)-hedge))<2.e-10
""")

    def test_settlement_transfer_and_same_policy(self):
        check("""
from higher_order import polynomial
a=Jets()
a.extend()
a.extend()
m=a.policy
x=m.base+np.random.default_rng(616).uniform(-.8,.8,(24,m.ns))*m.scale
y=m.controls(None,x)
# Independently undo the settlement and evaluate at canonical old h and F.
x0=x.copy()
x0[:,12:14]+=x[:,m.hslice]*(y['spot']-x[:,m.findex])[:,None]-m.base[m.hslice]*(y['spot']-m.base[m.findex])[:,None]
x0[:,m.hslice]=m.base[m.hslice]
x0[:,m.findex]=m.base[m.findex]
c=m.controls(None,x0)
for key in ['q','j','spot','forward','next_bonds','consumption','h']:
    assert np.max(abs(c[key]-y[key]))<1.e-12
assert max(y['settlement_error'])<PLAN['settlement_error_limit']
s=m.unpack_state(x[0])
_,r,_=at_point(m,s)
assert r['branch_count']==16 and len(r['residuals'])==431
verify_reference(m,s,r)
z=np.ones((len(x0),m.dim))
z[:,:-1]=((x0-m.base)/m.widths)[:,KEEP]
z[:,5]=(1-m.k0/c['capacity'])*m.k0/m.widths[6]
levels=1+sum(polynomial(b,z,n) for n,b in enumerate(m.real,1))
assert np.max(abs(m.positive_anchor[4]*levels[:,4]-c['spot']))<1.e-14
""")

    def test_previous_rejection_count_and_fresh_checkpoints(self):
        check("""
from collections import Counter
r=Counter(t[0] for t in saved_prior(ARCHIVE))
assert sum(r.values())==PLAN['prior_failures']==2823
a=Jets()
a.extend()
b=Counter(t[0] for t in extra(a.policy))
assert b=={'new_box':128,'new_child':512,'new_path':280,'new_long':480}
""")

    def test_full_release_record_and_failure_mutation(self):
        check("""
from verify_settled import DOC, guard
doc=json.loads(DOC.read_text(encoding='utf8'))
guard(doc)
r=doc['validation']
assert r['sampled_gate'] and r['original_states_reconciled']
assert r['reports']['rejected']['failed']==0
assert r['reports']['new']['groups']['new_long']['n']==480
assert 0 < r['largest_raw_residual'] < 1.e-8
r['reports']['new']['raw_peak']=1.e-4
try:
    guard(doc)
except ValueError:
    pass
else:
    raise AssertionError('mutated pass accepted')
""")
