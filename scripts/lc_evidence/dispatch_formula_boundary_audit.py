"""#940. Signed #937 endpoint checks with a single terminal worker KKT row."""
from copy import copy
from pathlib import Path

import numpy as np

from . import dispatch_formula_audit as prior, dispatch_formula_model as formula
from . import live_worker_verify as worker
from .record import ROOT, require

FILES = list(dict.fromkeys([*prior.FILES,*worker.FILES,
                            Path(__file__),Path(__file__).with_name('dispatch_formula_boundary.py'),
                            ROOT/'tests/test_lc_dispatch_formula_boundary_audit.py']))
base,old,ck = prior.base,prior.old,prior.ck
peak,combine,credit = prior.peak,prior.combine,prior.credit
W_COLUMN = 10


def leaf(t,x,v,z=None,native=None):
    """Retain the independently audited native rows except the terminal W pair."""
    core,m = t.core,t.m
    require(3+list(core.fixed).index(W_COLUMN)==W_COLUMN and core.fixed[6]==9
            and core.closure=='worker','Original positions for the D and F terminal controls')
    z = t.allocation(x,v) if z is None else z
    native = formula.Formula(core,t.path,t.share) if native is None else native
    errors = prior.leaf(native,x,v,z)
    target = prior.production.target(core,x,z['spot'])
    expected,checks = worker.terminal(m,x,z,target[:,W_COLUMN])
    slack = worker.slack(m,z)
    delta = v[:,W_COLUMN]-target[:,W_COLUMN]
    expected_v = np.minimum(slack/m.c0.output,delta)
    checks['worker_control'] = peak(expected-expected_v)
    raw,scaled = (t.residual(x,v,None,s) for s in (False,True))
    ordinary_raw,ordinary_scaled = (native.residual(x,v,None,s) for s in (False,True))
    require(all(prior._array(u,v.shape) for u in (raw,scaled,ordinary_raw,ordinary_scaled)),
            'Complete finite raw and scaled terminal rows')

    keep = np.delete(np.arange(v.shape[1]),W_COLUMN)
    checks['other_terminal_rows'] = max(prior._zero(raw[:,keep],ordinary_raw[:,keep]),
                                        prior._zero(scaled[:,keep],ordinary_scaled[:,keep]))
    checks['worker_row'] = peak(raw[:,W_COLUMN]-expected,scaled[:,W_COLUMN]-expected,
                                raw[:,W_COLUMN]-scaled[:,W_COLUMN])
    other_error = errors['leaf_match']
    ordinary_raw[:,W_COLUMN] = ordinary_scaled[:,W_COLUMN] = expected
    errors.update(checks)
    errors.update(leaf_raw=peak(raw,ordinary_raw)+other_error,
                  leaf_scaled=peak(scaled,ordinary_scaled)+other_error,
                  leaf_fixed=peak(ordinary_raw[:,3:26])+other_error,
                  leaf_match=max(other_error,checks['worker_row'],checks['other_terminal_rows']))
    return errors


def _parent(t,native,x,v,z,clear,states,choices,terminal):
    # The dynamic ledger already expands both collateral signs and tests the fold.
    errors,low = prior.parent(t,x,v,z,clear,states,choices,False)
    child = choices.reshape(len(x),8,32)
    errors['unchanged_dynamic'] = max(prior._zero(t.residual(x,v,child,s),native.residual(x,v,child,s))
                                     for s in (False,True))
    if terminal:
        future = prior.timed.transition(t.core,x,z).reshape(-1,27)
        policy = np.repeat(choices,2,axis=0)
        require(len(future)==len(policy)==16*len(x),'Both terminal collateral signs')
        f = t.allocation(future,policy)
        low = worker.update_strict(t.core,future,f,low)
        combine(errors,leaf(t,future,policy,f,native))
    return errors,low


def _worker_census(room):
    require(room.ndim==1 and len(room)>0 and np.isfinite(room).all(),'Worker debt by retained address')
    tol = ck.threshold('raw')
    return dict(worker_min=float(room.min()),worker_binding=int((abs(room)<=tol).sum()),
                worker_over=int((room < -tol).sum()))


def _sign(t,native,X,V,key,sign):
    m,H = t.m,len(V)-1
    root = X[0][0]
    measured = root[18]+m.e*root[19]/m.loss+m.pickup_r*(root[19]-(1.-m.late)*root[5])/m.late
    maximum = dict(initial=peak(root-t.s,root-base._opening(t,key,sign)[:27],measured-key['cover']*m.c0.q))
    minimum,margins,branches = {},[],0
    for j,(a,b) in enumerate(zip(X,V,strict=True)):
        blocks,rooms = [],[]
        width = 768 if j==H else 80
        for i in range(0,len(b),width):
            stop = min(i+width,len(b))
            x,v = a[i:stop],b[i:stop]
            z,errors,low,_,_,clear = prior._controls(t,x,v)
            blocks.append((credit.slack(m,z),z['fee']-m.share*z['U'],z['fee'],z['inv']))
            rooms.append(worker.slack(m,z))
            if j==H:
                low = worker.update_strict(t.core,x,z,low)
                combine(errors,leaf(t,x,v,z,native))
            combine(maximum,errors)
            combine(minimum,low,True)
            if j<H:
                sl = slice(8*i,8*stop)
                errors,low = _parent(t,native,x,v,z,clear,X[j+1][sl],V[j+1][sl],j+1==H)
                combine(maximum,errors)
                combine(minimum,low,True)
                branches += len(x)*16
        summary = base._margins(m,j,blocks)
        summary.update(_worker_census(np.concatenate(rooms)))
        margins.append(summary)
    limit = float(t.measure(X,V)['limit'])
    require(branches==16*(8**H-1)//7 and np.isfinite(limit)
            and all(np.isfinite(list(r.values())).all() for r in (maximum,minimum,*margins)),
            'Complete finite dual-collateral audit')
    failed = {k:f for k,f in maximum.items() if f>ck.threshold(base.ALIASES.get(k,k))}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] or r['worker_over'] for r in margins)
    return dict(sign=sign,fraction=1.,branches=branches,passed=bool(ok),failed=failed,bad=bad,
                maxima=maximum,minima=minimum,limit=limit,margins=margins)


def verify(t,X,V,key):
    """Independently re-expand both root signs without changing the caller's tree."""
    prior._endpoint(t)
    old.old.informed._index(key['sign'],range(1,16,2))
    m,core = t.m,t.core
    require(len(X)==len(V)==5 and (t.ns,t.nu)==(27,32) and m is core.m and
            (core.ix,core.mode,core.lam,core.closure,core.extra)==(1,'near',1.,'worker',False) and
            (m.loss,m.pickup_r,m.e,m.late,m.tau,m.title_excluded)==(.99,.09375,.25,.25,.5,0.) and
            m.flex_k==m.u>0. and np.array_equal(m.prob,np.full(16,1./16)) and
            np.array_equal(t.prob,np.full(8,1./8)) and m.c0.output>0.,
            'Original full-weight #937 problem with the terminal worker floor')
    for j,(x,v) in enumerate(zip(X,V,strict=True)):
        require(prior._array(x,(8**j,27)) and prior._array(v,(8**j,32)), 'Complete signed layers')
    native = formula.Formula(core,t.path,t.share)
    candidate = copy(t)
    output = []
    for side,sign in enumerate((key['sign'],key['sign']-1)):
        expected = base._opening(candidate,key,sign)[:27]
        if not side:
            require(peak(t.s-expected,X[0][0]-expected)<=ck.threshold('initial'),'Signed native opening')
        candidate.s = expected
        rebuilt = old.arrival.b.states(candidate,V)
        for j,(given,layer) in enumerate(zip(X,rebuilt,strict=True)):
            diff = given-layer
            diff[:,3] -= side*2.*m.p.shock_scales[3]*m.p.shock_persistence[3]**j
            old.arrival.rr.close(diff,0.,old.arrival.b.K['state'])
        output.append(_sign(candidate,native,rebuilt,V,key,sign))
    return output
