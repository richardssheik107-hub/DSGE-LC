"""#714. Complete original BOTH acceptance under the larger near allowance."""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_screen as screen, live_interest, live_limits
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_exposure_20261228.json'
FILES = list(dict.fromkeys([*screen.FILES,*live_limits.FILES,*live_interest.FILES,
                            REG,Path(__file__).resolve()]))
DEPTH, TOL = 4, 1.e-8
EDGES_PER_SIGN = 16*sum(8**j for j in range(DEPTH))
ALIASES = dict(transition_plan='transition',shock_all='shock',paid_carry='transition')
SIGNS = np.array(list(product((-1.,1.),repeat=4)))


def _layout(t, X, V):
    m = t.m
    require(t.clock is m and (t.ix,t.mode,t.ns,t.nu,t.lam,t.closure,t.extra)==
            (1,'near',27,32,1.,'worker',False) and m.ns==27 and m.nu==26
            and m.e==m.late==.25 and m.pickup_r==.09375 and m.flex_k==m.u
            and m.title_excluded==0. and not hasattr(m,'guard_rho')
            and np.array_equal(m.eps,SIGNS) and np.array_equal(m.prob,np.full(16,1./16))
            and np.array_equal(t.prob,np.full(8,1./8)), 'Original BOTH regime and signed kernel')
    ratio = live_limits.sizes()['near','max']
    require(np.isfinite([t.volume,t.unit,m.c0.q,ratio]).all()
            and min(t.volume,t.unit,m.c0.q,ratio)>0.
            and abs(t.volume/m.c0.q-ratio)<=1.e-12, 'Registered near_max allowance')
    require(len(X)==len(V)==DEPTH+1,'Complete four-step states and controls')
    for j,(x,v) in enumerate(zip(X,V,strict=True)):
        for a,width in ((x,27),(v,32)):
            require(isinstance(a,np.ndarray) and a.shape==(8**j,width) and a.dtype.kind in 'fiu'
                    and np.isfinite(a).all(), 'Finite ordinary four-step tree')


def _sign(row, sign):
    limit,hi,lo = row['limit'],row['maxima'],row['minima']
    require(type(row['sign']) is int and row['sign']==sign and type(row['branches']) is int
            and row['branches']==EDGES_PER_SIGN and row['fraction']==1.
            and type(row['passed']) is bool and np.isfinite(limit) and limit>=0.
            and {'raw','scaled','leaf_raw','leaf_scaled','volume','old_limit'}<=hi.keys()
            and {'strict','wealth','collateral'}<=lo.keys()
            and all(np.isfinite(v) and v>=0. for v in hi.values())
            and all(np.isfinite(v) for v in lo.values()), 'Both original signs and native successor rows')
    margins = row['margins']
    require(len(margins)==DEPTH+1 and all(
        (r['month'],r['n'])==(j,8**j) and all(np.isfinite(v) for v in r.values())
        and all(type(r[k]) is int and 0<=r[k]<=8**j for k in ('over','nonpositive','binding','zero'))
        for j,r in enumerate(margins)), 'Original margins on every stored layer')
    failed = {k:v for k,v in hi.items() if v>screen.ck.threshold(ALIASES.get(k,k))}
    bad = {k:v for k,v in lo.items() if v<=0.}
    passed = limit<=screen.ck.threshold('raw') and not failed and not bad and not any(
        r['over'] or r['nonpositive'] for r in margins)
    require((row['failed'],row['bad'],row['passed'])==(failed,bad,passed),'Same signed tolerance verdict')


def audit(t, X, V, key):
    """Reopen 16 successors at both original collateral extremes.

    The caller keeps the signed #607 opening, holdings, terminal policy,
    and risk scale intact. Only the new dynamic position allowance is wider.
    """
    plan = read(REG)
    require(plan['id']==714 and plan['depth']==DEPTH and plan['tol']==TOL==screen.ck.threshold('raw')
            and plan['arms']==['D','near_max'], 'Original registered exposure experiment')
    _layout(t,X,V)
    sign = key['sign']
    require(type(sign) is int and sign in range(1,16,2),'Registered positive collateral representative')
    rows = screen.verify(t,X,V,key)
    require(isinstance(rows,list) and len(rows)==2,'Complete original pair of checks')
    for row,s in zip(rows,(sign,sign-1),strict=True):
        _sign(row,s)
    return dict(passed=all(r['passed'] for r in rows),limit=max(float(r['limit']) for r in rows),
                signs=rows,edges=sum(r['branches'] for r in rows),
                failed=sorted({k for r in rows for k in r['failed']}),
                bad=sorted({k for r in rows for k in r['bad']}))
