"""#518. Conditional dispatch support and a two-line marginal cost diagnostic.

These are relaxations of signed solutions, not new equilibria. The observed
log change is never a price. Numeric wedges are meaningful only on eligible
fixed-salt, fixed-parent edges, in marginal model price units.
"""
from pathlib import Path

import numpy as np

from . import delivery_capacity_branches as model
from .record import ROOT, read, require

DOC = ROOT/'references/lc_evidence_delivery_dispatch_envelope_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*model.FILES,*[ROOT/f for f in P['sources']],DOC,Path(__file__).resolve()]))
EPS,STATE = P['tolerance'],P['state_tolerance']
SCENARIOS = ('fixed_salt_child','fixed_salt_both','all_routes_child','all_routes_both')


def observed(value):
    pair = np.asarray(value,dtype=float)
    require(pair.shape==(2,) and np.isfinite(pair).all() and pair[0]<=pair[1],
            'Closed observed interval of log changes')
    return pair


def ratio(q):
    return np.log(q[...,0])-np.log(q[...,1])


def bounds(owned,toll,limit,fixed_salt):
    """Exact extrema of log TOTAL output ratios on the own box intersected with a plane."""
    o,t,c = [np.asarray(x,dtype=float) for x in (owned,toll,limit)]
    require(o.shape==t.shape==c.shape and o.ndim>=1 and o.shape[-1]==3
            and all(np.isfinite(v).all() for v in (o,t,c)) and
            o.min()>=0. and t.min()>0. and c.min()>0.,'Three positive toll and capacity columns')
    if fixed_salt:
        total = o[...,0]+o[...,1]
        valid = (total<=c[...,0]+c[...,1]) & (o[...,2]<=c[...,2])
        xmin = np.maximum(0.,total-c[...,1])
        xmax = np.minimum(total,c[...,0])
        ymin = np.maximum(0.,total-c[...,0])
        ymax = np.minimum(total,c[...,1])
    else:
        total = o.sum(axis=-1)
        valid = total<=c.sum(axis=-1)
        # The smallest sc and largest mica are simultaneously attainable.
        # Unused mass goes to salt. Swap sc and mica for the opposite edge.
        xmin = np.maximum(0.,total-c[...,1]-c[...,2])
        xmax = np.minimum(total,c[...,0])
        ymin = np.maximum(0.,total-c[...,0]-c[...,2])
        ymax = np.minimum(total,c[...,1])
    full = (o[...,:2]==c[...,:2]).all(axis=-1) if fixed_salt else (o==c).all(axis=-1)
    xmin = np.where(full,c[...,0],xmin)
    ymin = np.where(full,c[...,1],ymin)
    lower = np.log(t[...,0]+xmin)-np.log(t[...,1]+ymax)
    upper = np.log(t[...,0]+xmax)-np.log(t[...,1]+ymin)
    valid = valid & (lower<=upper) & (xmin<=xmax) & (ymin<=ymax)
    return dict(lower=np.where(valid,lower,np.nan),upper=np.where(valid,upper,np.nan),
                valid=valid,sc_lower=xmin,sc_upper=xmax)


def compare(parent,child,parent_log,observed_q,both):
    """Compare one closed support per edge. No replacement by the convex hull of siblings."""
    a,b = observed(observed_q)
    low = child['lower']-(parent['upper'] if both else parent_log)
    high = child['upper']-(parent['lower'] if both else parent_log)
    valid = child['valid'] & (parent['valid'] if both else np.isfinite(parent_log))
    gap = np.where(valid,np.maximum(0.,np.maximum(a-high,low-b)),np.nan)
    compatible = valid & (gap==0.)
    status = np.where(compatible,'compatible',np.where(gap>EPS,'separated','uncertain'))
    return dict(lower=low,upper=high,gap=gap,compatible=compatible,status=status,valid=valid)


def split_cost(m,owned,toll,slots,pressure,parent_log,observed_q):
    """Minimum relative cost shift W (sc minus mica); salt output stays fixed.

    The previous capacity multipliers are endogenous. The ore pressures, cost
    curves, line slots and all exogenously assigned toll quantities stay fixed.
    """
    o,t,O,rho = [np.asarray(v,dtype=float) for v in (owned,toll,slots,pressure)]
    require(rho.shape==o.shape[:-1]+(2,) and np.isfinite(rho).all() and
            min(m.slopes)>0. and m.A>0. and m.usable>0.,'Two finite ore pressures and convex costs')
    limits = bounds(o,t,O*m.usable,True)
    L,H = limits['sc_lower'],limits['sc_upper']
    lo,hi = limits['lower']-parent_log,limits['upper']-parent_log
    M = o[...,0]+o[...,1]
    r0 = m.c0.q/m.A
    s0,s1 = m.slopes[:2]
    slope = s0/O[...,0]+s1/O[...,1]
    def difference(x):
        return (s0*(x/O[...,0]-r0)+rho[...,0]
                -s1*((M-x)/O[...,1]-r0)-rho[...,1])

    def inverse(change):
        # The sc share of both TOTAL flows is logistic(parent_log+change).
        fraction = np.exp(-np.logaddexp(0.,-(parent_log+change)))
        return (M+t[...,0]+t[...,1])*fraction-t[...,0]

    def solve(a,b):
        eligible = limits['valid'] & (a<=hi) & (b>=lo)
        touches_low,touches_high = a<=lo,b>=hi
        left = np.where(touches_low,L,inverse(np.where(eligible,a,0.)))
        right = np.where(touches_high,H,inverse(np.where(eligible,b,0.)))
        require(np.all(~eligible | ((left>=L-STATE) & (right<=H+STATE) & (left<=right+STATE))),
                'Monotone dispatch inversion')
        # Roundoff in an inverse must not move a targeted physical endpoint.
        left = np.where(a==hi,H,np.minimum(H,np.maximum(L,left)))
        right = np.where(b==lo,L,np.minimum(H,np.maximum(L,right)))
        # If x=L the KKT requires W >= -D(L). If x=H it requires
        # W <= -D(H). At a singleton neither sign is required.
        cost_down = np.where(touches_low,0.,np.maximum(0.,difference(left)))
        cost_up = np.where(touches_high,0.,np.maximum(0.,-difference(right)))
        signed = cost_up-cost_down
        zero = -difference(0.)/slope
        target = np.minimum(right,np.maximum(left,zero))
        return eligible,signed,target

    a,b = observed(observed_q)
    eligible,signed,x = solve(a,b)
    _,wider,_ = solve(a-EPS,b+EPS)
    require(np.all(~eligible | (abs(wider)<=abs(signed)+STATE)),'Relaxing observations cannot raise the bound')
    change = np.log(t[...,0]+x)-np.log(t[...,1]+(M-x))-parent_log
    require(np.all(~eligible | ((change>=a-STATE) & (change<=b+STATE))),
            'Witness attains observed change')
    def keep(values):
        return np.where(eligible,values,np.nan)
    return dict(eligible=eligible,signed=keep(signed),absolute=keep(abs(signed)),
                lower_bound=keep(np.minimum(abs(wider),abs(signed))),sc_owned=keep(x),
                mica_owned=keep(M-x),target=keep(change),at_lower=eligible & (x==L),
                at_upper=eligible & (x==H))


def _batch(t,x0,u0,x1,u1,obs):
    m = t.m
    n = len(x0)
    parent,z = model.extract(t,x0,u0)
    signed = m.successors(x0,z)
    require(signed.shape==(n,16,27),'Original collateral support')
    model.check(x1,signed[:,1::2].reshape(-1,27),'Ordered physical successors')
    child = model.levels(t,x1,u1)
    def view(a):
        return a.reshape(n,8,-1)
    initial = ratio(parent['q'])[:,None]
    out = dict(actual=ratio(view(child['q']))-initial)
    slot0 = m.positive_anchor[19:22]*np.exp(u0[:,19:22])*m.other
    slot1 = m.positive_anchor[19:22]*np.exp(u1[:,19:22])*m.other
    for label,fixed in [('fixed_salt',True),('all_routes',False)]:
        p = bounds(parent['owned'],parent['toll'],m.usable*slot0,fixed)
        p = {k:v[:,None] for k,v in p.items()}
        c = bounds(view(child['owned']),view(child['toll']),m.usable*view(slot1),fixed)
        for suffix,both in [('child',False),('both',True)]:
            out[label+'_'+suffix] = compare(p,c,initial,obs,both)
    pressure = m.kR*u1[:,22:24]
    rates = child['owned'][:,:2]/slot1[:,:2]
    marginal = m.slopes[:2]*(rates-m.c0.q/m.A)+pressure+u1[:,26:28]*m.c0.spot
    model.check(marginal[:,0],marginal[:,1],'Signed own-cell KKT with original rents',EPS)
    out['wedge'] = split_cost(m,view(child['owned']),view(child['toll']),view(slot1),
                              view(pressure),initial,obs)
    require(np.array_equal(out['wedge']['eligible'],out['fixed_salt_child']['compatible']),
            'Only report wedges for an actual fixed-parent physical intersection')
    return out


def independent(t,x0,u0,x1,u1,observed_q):
    """One date. All returned arrays have shape (N,8). Mask ineligible wedge values before export."""
    obs = observed(observed_q)
    x0,u0 = model.inputs(x0,u0)
    x1,u1 = model.inputs(x1,u1)
    require(len(x1)==8*len(x0),'Exactly eight physical successors per parent')
    parts = []
    for start in range(0,len(x0),model.BLOCK):
        stop = min(len(x0),start+model.BLOCK)
        sub = slice(8*start,8*stop)
        parts.append(_batch(t,x0[start:stop],u0[start:stop],x1[sub],u1[sub],obs))
    out = dict(actual=np.concatenate([p['actual'] for p in parts]))
    for k in (*SCENARIOS,'wedge'):
        out[k] = {name:np.concatenate([p[k][name] for p in parts]) for name in parts[0][k]}
    return out
