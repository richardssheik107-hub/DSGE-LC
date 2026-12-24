"""Finite-window local test of price, production, stocks and carry.

The test holds the equilibrium derivatives of each design fixed. Reweighting
their shock contributions is an optimistic moment diagnostic, not a new
equilibrium for alternative distributions. It does not rule out a sample path.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import market_joint as mj, stock_refit as fit
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_stock_tradeoff_20261224.json'
FILES = list(dict.fromkeys([*mj.FILES, *fit.FILES, Path(__file__).resolve()]))
PLAN = dict(grid=[j/4 for j in range(17)], origins=[20,36,52], periods=15, labels=mj.LABELS,
            guards=1.e-8, shock_channels=['z_omega','z_m','z_pj'],
            physical_shares=[0.,1.], omitted=list(range(15)), paths=8192, seed=202612241651,
            outcome="demeaned cross-products divided by demeaned squared real price changes",
            scope="local, retrospective grid, separate empirical extrema, not identification")



def impulses(s):
    """Re-solve the local portfolio and linear policy before propagating each input."""
    require(s in PLAN['grid'], 'Outside grid')
    pq = fit.fj.pq
    original = pq.KEYS,pq.CASES
    key = 'same_all_peak_local_'+str(round(4*s))
    try:
        case = dict(pq.CASES['same_all_peak_4'],inventory=s)
        pq.KEYS = [*pq.KEYS,key]
        pq.CASES = {**pq.CASES,key:case}
        local = fit.fj.fa.Access(key,'joint',True)
    finally:
        pq.KEYS,pq.CASES = original
    m = local.m
    fit.check(m,s)
    u = np.eye(m.ns,4)*np.array(m.p.shock_scales)/m.scale[:4]
    H = max(PLAN['origins'])+PLAN['periods']+1
    path = []
    for _ in range(H):
        path.append(np.vstack([u,local.G@u]))
        u = local.T@u
    # At the common stationary anchor only; no simulated level used here.
    path = np.array(path).transpose(0,2,1)
    _, z = local.decode(1.e-23j*path.reshape(H*4,-1), np.zeros((H*4,2)))
    h = np.column_stack([np.log(z[k]) for k in ('spot','q','inv','physical','forward')]
                        +[np.log((z['physical']+z['inv'])/2)])
    h = h.imag.reshape(H,4,6)/1.e-23
    require(np.isfinite(h).all() and np.max(abs(h[:,3])) < 1.e-12, 'Inactive collateral channel')
    inv, full = (float(local.anchor[k][0]) for k in ('inv','physical'))
    np.testing.assert_allclose(h[:,:,5],(inv*h[:,:,2]+full*h[:,:,3])/(inv+full),atol=1.e-13,rtol=0)
    return h[:,:3], dict(derivative=float(local.quality['derivative']),
                         linear=float(local.quality['linear']),hedge=float(local.quality['hedge']),
                         neutral=int(local.quality['neutral']),inactive=float(abs(h[:,3]).max()))


def blocks(h, start, col):
    """Each column in time is a distinct innovation date, without future shocks."""
    length = PLAN['periods']
    g = np.diff(h, axis=0, prepend=np.zeros_like(h[:1]))[:,:,[0,1,col,4]]
    g[:,:,3] = h[:,:,4]-h[:,:,0]
    x = np.zeros((length,start+length+1,3,4))
    for t in range(length):
        current = start+t+1
        x[t,:current+1] = g[current::-1]
    return x


def moments(x):
    v = x-x.mean(axis=0)
    return np.einsum('tsij,tsik->ijk',v,v)/(len(v)-1)


def market(x):
    z = x-x.mean(axis=1,keepdims=True)
    return (z[:,:,0:1]*z[:,:,1:4]).sum(1)/(z[:,:,0:1]**2).sum(1)


def limits(obs):
    return [float(obs[:,0].min()),float(obs[:,1].max()),float(obs[:,2].max())]


def floor(v, target):
    """The intersection of a 3-source simplex and q >= target has only edge/vertex extrema."""
    pts = [r for r in v if r[0] >= target]
    for u in v:
        for w in v:
            if u[0] < target < w[0]:
                pts.append(u+(w-u)*((target-u[0])/(w[0]-u[0])))
    require(pts, 'Quantity constraint alone infeasible')
    return np.min(pts,axis=0)


def screen(cov, bounds):
    # Normalize each innovation by its price contribution. The denominator
    # is independent of how much committed stock appears in the survey.
    a = np.array(cov)
    require(a.shape==(2,3,4,4) and a[:,:,0,0].min()>1.e-15,'Price variation')
    t = a[:,:,0,1:]/a[:,:,0,:1]
    np.testing.assert_allclose(t[0][:,[0,2]],t[1][:,[0,2]],rtol=0,atol=1.e-11)
    q, i, b = bounds
    x, y = [floor(j,q) for j in t]
    # A fixed nonnegative background shrinks the inventory slope toward 0.
    lower_i = min(0.,float(x[1]),float(y[1]))
    lower_b = float(min(x[2],y[2]))
    return dict(free=float(x[1]),full=float(y[1]),lower_i=lower_i,lower_b=lower_b,
                reject_i=bool(lower_i>i+PLAN['guards']),reject_b=bool(lower_b>b+PLAN['guards']))


def simulation(h, signs, limits_):
    """A single history can breach an expected-moment bound. Count, do not exclude."""
    out = []
    q, i, b = limits_
    for t in PLAN['origins'][:2]:
        x = blocks(h,t,5)
        y = signs[:,:x.shape[1]].reshape(len(signs),-1)@x.reshape(len(x),-1,4).transpose(1,0,2).reshape(-1,60)
        values = market(y.reshape(-1,len(x),4))
        cond = np.column_stack([values[:,0]>=q,values[:,1]<=i,values[:,2]<=b])
        out.append(int(cond.all(1).sum()))
    return out


def same_clock(cov, observed):
    """Follow-up only for windows not separated by the looser envelope.

    For a single observed calendar, q and b must use the same weights.
    A minimum over the two endpoint inventory definitions is exact because
    at the anchor all intermediate log-stock derivatives are convex mixtures.
    """
    v = cov[:,:,0,1:]/cov[:,:,0,:1]
    count = 0
    for q,i,b in observed:
        require(i < 0, 'Adverse slope required for dilution argument')
        for mat in v:
            lp = linprog(mat[:,1], A_ub=[-mat[:,0],mat[:,2]], b_ub=[-q,b],
                         A_eq=[[1.,1.,1.]],b_eq=[1.],bounds=(0,None),method='highs',
                         options={'primal_feasibility_tolerance':1.e-9,
                                  'dual_feasibility_tolerance':1.e-9})
            require(lp.status in (0,2), 'Inconclusive tradeoff LP')
            if lp.success and lp.fun <= i+PLAN['guards']:
                count += 1
                break
    return count


def solve(h, obs):
    seq = []
    targets = []
    for drop in [None,*PLAN['omitted']]:
        idx = np.arange(15)!=drop
        targets.append(limits(market(obs[:,idx,:])))
    for start in PLAN['origins']:
        two = [blocks(h,start,j) for j in (2,3)]
        for k, drop in enumerate([None,*PLAN['omitted']]):
            idx = np.arange(15)!=drop
            cov = np.array([moments(a[idx]) for a in two])
            bound = screen(cov,targets[k])
            matched = 0 if bound['reject_i'] or bound['reject_b'] else same_clock(cov,market(obs[:,idx,:]))
            seq.append(dict(start=start,drop=drop,**bound,**dict(zip('qib',targets[k])),
                            matched=matched))
    return seq


def stats(seq):
    return dict(tests=len(seq),matched=sum(r['matched'] for r in seq),
                excluded=sum(r['reject_i'] or r['reject_b'] for r in seq),
                by_i=sum(r['reject_i'] for r in seq),by_b=sum(r['reject_b'] for r in seq),
                min_gap=min(max(r['lower_i']-r['i'], r['lower_b']-r['b']) for r in seq))


def validate(d):
    check_hashes(d,FILES)
    require(d['plan']==PLAN and len(d['cases'])==len(PLAN['grid']), 'Specification')
    for v,s in zip(d['cases'],PLAN['grid'],strict=True):
        require(v['s']==s and v['errors']['neutral']==3 and v['errors']['linear']<1.e-8
                and v['errors']['hedge']<1.e-7 and v['errors']['inactive']<1.e-12,
                'Local diagnostics')
        require(len(v['full'])==3 and stats(v['full'])==v['coverage'] and
                v['leave_one']['tests']==45 and len(v['counts'])==2 and
                all(0<=k<=PLAN['paths'] for k in v['counts']), 'Window coverage')
    return d


def run(base,out):
    private_directory(out)
    obs = mj.observations(base,base/'夜间推进_20261223')[0][:,:15]
    require(obs.shape==(48,15,4), 'Matched months')
    bounds = limits(market(obs))
    signs = np.random.default_rng(PLAN['seed']).choice([-1.,1.],(PLAN['paths'],68,4))[:,:,:3]
    cases,detail,series = [],[],[]
    for s in PLAN['grid']:
        h,errors = impulses(s)
        seq = solve(h,obs)
        full = [r for r in seq if r['drop'] is None]
        cut = [r for r in seq if r['drop'] is not None]
        count = simulation(h, signs, bounds)
        cases.append(dict(s=s,errors=errors,full=full,coverage=stats(full),leave_one=stats(cut),counts=count))
        print(s,stats(full),stats(cut)['excluded'],count,flush=True)
        detail.extend(dict(s=s,**r) for r in seq)
        series.append(h)
    bank = out/'linear.npz'
    with bank.open('xb') as f:
        np.savez_compressed(f, responses=np.stack(series),obs=obs,signs=signs)
    record = dict(sha256_lf=fingerprints(FILES),plan=PLAN,bounds=bounds,cases=cases,
                  linear=digest(bank),selection=False)
    return finish(out,validate(record),{'limits.csv':detail})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for opt in ['base','out']:
        p.add_argument('--'+opt,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    report=run(args.base,args.out)
    if args.publish:
        write_json(OUT,report)
