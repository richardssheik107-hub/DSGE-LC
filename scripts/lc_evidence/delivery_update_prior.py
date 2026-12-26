"""#553. Does a plan-updated conditional subtree still join its old parent?"""
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_informed_verify as original, delivery_informed_vintage as vintage
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_delivery_update_prior_20261226.json'
P = read(REG)
FILES = list(dict.fromkeys([*original.FILES,*vintage.FILES,REG,Path(__file__).resolve()]))
EPS, STATE, POSITION = P['raw'], P['state'], P['position']
DATES = vintage.DATES
MODES = ('control','updated')
GROUPS = dict(static=(0,1,2),output=(3,),starts=(4,),orders=(5,),bonds=(6,7,8,9),
              futures=(10,11,12),capital=(13,14,15,16,17),schedule=(18,),stock=(19,),
              invoice=(20,),activation=(21,22,23),ore=(24,25),capacity=(26,27,28,29,30,31))
OTHER = tuple(i for k,g in GROUPS.items() if k not in ('schedule','futures') for i in g)
LABELS = (*GROUPS,'inheritance','other_transition','transition','old_plan','new_plan',
          'owner_I','owner_D','owner_F','portfolio','other_equations','all_equations',
          'seam','without_inheritance','replacement')
ck = original.ck


def close(a,b,tol=STATE):
    a,b = np.asarray(a),np.asarray(b)
    require(a.shape==b.shape and np.max(abs(a-b))<=tol,'Parent reconstruction mismatch')


def maximum(a):
    return np.max(abs(a).reshape(len(a),-1),axis=1)


def criterion(h,premium,limit):
    """Direct owner premium restrictions in price units, including quota endpoints."""
    if limit is None:
        return abs(premium)
    require(limit>POSITION and np.max(abs(h))<=limit+EPS,'Feasible quota positions')
    return np.where(h>=limit-POSITION,np.maximum(0.,-premium),
                    np.where(h<=-limit+POSITION,np.maximum(0.,premium),abs(premium)))


def moments(p,z,f):
    """Current marginal utilities cancel in the normalized conditional moments."""
    n = len(z['q'])
    c = f['consumption'].reshape(n,8,4)
    require(c.min()>0 and z['consumption'].min()>0 and f['q'].min()>0 and f['spot'].min()>0,
            'Positive successor outcomes')
    weights = c[:,:,1:]**(-np.asarray(p.gamma[1:]))
    weights /= weights.sum(axis=1,keepdims=True)
    q = f['q'].reshape(n,8)
    target = (q*weights[:,:,0]).sum(1)
    prices = (f['spot'].reshape(n,8,1)*weights).sum(1)
    discount = p.beta*(z['consumption'][:,None,1]/c[:,:,1])**p.gamma[1]
    return target,prices,discount.mean(1)


def record(metrics):
    values = {k:np.asarray(v) for k,v in metrics.items()}
    require(set(values)==set(LABELS) and all(a.ndim==1 and np.isfinite(a).all() and
            a.min()>=0 for a in values.values()),'Complete finite parent metrics')
    return {k:dict(peak=float(a.max()),failed=int((a>(STATE if k in
                   ('inheritance','other_transition','transition') else EPS)).sum()),
                   values=a.tolist()) for k,a in values.items()}


def check(t,state,z,expected,children,policy):
    """The supplied child state must survive into the parent expectations."""
    m,n = t.m,len(state)
    f = t.allocation(children,policy)
    q0,p0 = m.c0.q,m.c0.spot
    target,prices,mass = moments(m.p,z,f)
    old = z['planned']
    new = children[::8,17]
    close(children[:,17],np.repeat(new,8))
    premium = prices-z['forward'][:,None]
    near = t.mode=='near'
    gaps = criterion(z['h'],premium,t.volume if near else None)/p0
    require(np.max(abs(z['h'].sum(1)))<=POSITION,'Parent futures clearing')
    raw,scaled = [t.equations(state,z,f,flag) for flag in (False,True)]
    require(raw.shape==scaled.shape==(n,32),'Every parent equation')
    # plan discrepancy in quantities, and the actual Euler row in raw and scaled units.
    close(raw[:,18],mass*(old-target))
    close(scaled[:,18],mass*(old-target)/m.qref)
    if near:
        projected,_ = ck.risk.intervals(z['h'],prices,z['forward'],t.volume,t.unit)
        close(raw[:,10:13],projected,EPS)
        close(scaled[:,10:13],projected/np.array([p0,q0,q0]),EPS)
    both = np.maximum(abs(raw),abs(scaled))
    metrics = {k:maximum(both[:,idx]) for k,idx in GROUPS.items()}
    delta = children.reshape(n,8,27)-expected
    plan_error = maximum(delta[:,:,17])
    other_error = maximum(delta[:,:,[k for k in range(27) if k!=17]])
    other = maximum(both[:,OTHER])
    metrics.update(inheritance=plan_error,other_transition=other_error,
                   transition=np.maximum(plan_error,other_error),
                   old_plan=abs(old-target)/q0,new_plan=abs(new-target)/q0,
                   owner_I=gaps[:,0],owner_D=gaps[:,1],owner_F=gaps[:,2],
                   portfolio=np.maximum(maximum(gaps),metrics['futures']),
                   other_equations=other,all_equations=maximum(both))
    # For combined tests a state miss at STATE is as decisive as an equation
    # miss at EPS. Keep these maxima in multiples of the equation tolerance.
    base = np.maximum.reduce([other,metrics['portfolio'],other_error*(EPS/STATE)])
    fixed = np.maximum.reduce([base,metrics['old_plan'],metrics['schedule']])
    substitute = abs(new-target)*mass*np.maximum(1.,1./m.qref)
    metrics.update(seam=np.maximum(fixed,plan_error*(EPS/STATE)),without_inheritance=fixed,
                   replacement=np.maximum.reduce([base,metrics['new_plan'],substitute]))
    return dict(metrics=record(metrics),actual=old.tolist(),inherited=new.tolist(),
                change=(new-old).tolist(),target=target.tolist(),discount_mass=mass.tolist(),
                old_signed=((old-target)/q0).tolist(),new_signed=((new-target)/q0).tolist(),
                replacement_row=((new-target)*mass).tolist(),
                replacement_scaled=((new-target)*mass/m.qref).tolist(),
                holdings=z['h'].tolist(),quote=z['forward'].tolist(),valuation=prices.tolist(),
                premium=premium.tolist(),raw=raw.tolist(),scaled=scaled.tolist())


def layout(x,v,start):
    require(len(x)==len(v)==5-start and
            all(a.shape==(8**k,width) and np.isrealobj(a) and np.isfinite(a).all()
                for seq,width in ((x,27),(v,32)) for k,a in enumerate(seq,start)),
            'Complete d4 tree or suffix with ordered siblings')


def inspect(t,x,v,X,V,j,ratio):
    """Compare one high-collateral #544 tree to one independently certified #550 suffix."""
    require(type(j) is int and j in (1,2) and np.isfinite(ratio) and ratio>0 and
            t.mode in ('near','free') and t.ix in (1,3) and not t.extra and t.m.link==0.
            and min(t.m.k,t.m.qref,t.m.c0.q,t.m.c0.spot)>0,'Registered plan-only experiment')
    layout(x,v,0)
    layout(X,V,j)
    m = t.m
    require(np.array_equal(m.eps,np.asarray(list(product((-1.,1.),repeat=4))))
            and np.array_equal(m.prob,np.full(16,1./16)) and np.array_equal(t.prob,np.full(8,1./8)),
            'Paired equal-probability support')
    origin = m.eps[1::2]*np.asarray(m.p.shock_scales)
    hits = np.flatnonzero(np.max(abs(origin-x[0][0,:4]),axis=1)<=STATE)
    require(len(hits)==1,'Unique original high-collateral sign')
    state,u = x[j-1],v[j-1]
    z = t.allocation(state,u)
    signed = ck.timed.transition(t,state,z)
    close(signed,m.successors(state,z))
    expected = signed[:,1::2]
    close(x[j],expected.reshape(-1,27))
    revised = x[j].copy()
    revised[:,17] = ratio*revised[:,4]
    close(X[0],revised)
    # The original #441 audit rebuilds the 16-state old transition internally.
    # It is a control only. Calling it on the new suffix would reset X[:,17].
    errors,room = ck.parent(t,state,z,x[j],v[j],False)
    require(all(a<=ck.threshold(k) for k,a in errors.items()) and min(room.values())>0.,
            'Independent original 16-sign parent verification')
    control = check(t,state,z,expected,x[j],v[j])
    require(not any(k['failed'] for k in control['metrics'].values()),
            'Certified old solution must satisfy the original parent restrictions')
    updated = check(t,state,z,expected,X[0],V[0])
    return dict(control_peak=float(max(errors.values())),ix=int(t.ix),mode=t.mode,pair=int(hits[0]),j=j,ratio=float(ratio),
                parents=len(state),control=control,updated=updated)


def summary(records):
    """Aggregate only a complete panel of eight distinct high-collateral signs per score."""
    require(set(records)<=set(DATES),'Only original book scores')
    complete = {d for d in DATES if records.get(d) is not None and len(records[d])==8
                and all(r is not None for r in records[d])}
    out = dict(months=len(DATES),complete=len(complete),missing=len(DATES)-len(complete),
               suppressed=int(len(complete)!=len(DATES)))
    if out['suppressed']:
        return out
    require(len({(r['ix'],r['mode']) for group in records.values() for r in group})==1,
            'One common model rule')
    for d,group in records.items():
        j = 2 if d==vintage.DELAYED else 1
        require(sorted(r['pair'] for r in group)==list(range(8)) and
                len({r['ratio'] for r in group})==1 and
                all(r['j']==j and r['parents']==8**(j-1) for r in group),
                'Eight different root pairs, original lag and one announcement')
        for r in group:
            for side in MODES:
                metrics = r[side]['metrics']
                require(set(metrics)==set(LABELS) and all(len(z['values'])==r['parents']
                        for z in metrics.values()) and
                        metrics==record({k:z['values'] for k,z in metrics.items()}),
                        'Reconcile retained violation counts')
            require(not any(z['failed'] for z in r['control']['metrics'].values()),'Old parent control')
    out.update(pairs=8*len(DATES),parents=sum(r['parents'] for v in records.values() for r in v))
    for side in MODES:
        result = {}
        for k in LABELS:
            missing = [[r[side]['metrics'][k]['failed'] for r in group] for group in records.values()]
            result[k] = dict(parents=sum(map(sum,missing)),pairs=sum(z>0 for row in missing for z in row),
                             months=sum(any(row) for row in missing),
                             all_pairs_months=sum(all(row) for row in missing),
                             all_parents_months=sum(sum(row)==sum(r['parents'] for r in group)
                                   for row,group in zip(missing,records.values(),strict=True)))
        out[side] = result
    return out
