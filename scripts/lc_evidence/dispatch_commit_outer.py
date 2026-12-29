"""#790. A joint outer set for two delivery months, one procurement and nine carry margins."""
from pathlib import Path

import numpy as np

from . import (dispatch_commit_balance as physical, dispatch_commit_inputs as inputs,
               dispatch_commit_order as order, dispatch_carry_cap as market)
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_commit_balance_20261229.json'
FILES = list(dict.fromkeys([*physical.FILES,*inputs.FILES,*order.FILES,*market.FILES,
                            market.PUBLIC,REG,Path(__file__).resolve()]))
D = physical.D
BASE = D+8+8+7
FULL = BASE+16
TOL = 1.e-8


def expand(rows,n):
    """Preserve homogeneous last coordinate, before attaching a second block."""
    x = np.asarray(rows)
    require(x.shape[-1]<=n,'Nested block size')
    y = np.zeros(x.shape[:-1]+(n,))
    y[...,:x.shape[-1]-1] = x[...,:-1]
    y[...,-1] = x[...,-1]
    return y


def physical_limits(a,b,s):
    """Installed production and descendant floors bound every new flexible shipment."""
    q1 = a['toll']+a['installed'].sum(-1)
    q2 = b['toll'][s]+b['installed'][s].sum(-1)
    floor = a['free_floor'].copy()
    floor[s] = a['free'][s]
    hi = a['flex']+q1-a['q']
    hi2 = b['flex'][s]+q2-b['q'][s]+.99*hi[s]+b['free_floor'][s]
    return hi+floor,hi2,-floor,hi


def hinge(rows,x,y,low,high):
    """Convex hull of y=max(0,x) over a valid scalar range."""
    one = np.eye(1,len(x),len(x)-1)[0]
    require(low<=high and np.isfinite([low,high]).all(),'Hinge interval')
    if low>=0.:
        rows.extend([y-x,x-y])
    elif high<=0.:
        rows.extend([y,-y])
    else:
        rows.extend([-y,x-y,y-(x-low*one)*(high/(high-low))])


def weighted_hinges(rows,dev,result,intercepts,slopes,weights,lo,hi):
    """Outer support of the eight next service prices as a function of one stock."""
    require(lo<hi and np.min(weights)>0. and np.max(slopes)<0.,'Convex service aggregate')
    e = np.eye(1,len(dev),len(dev)-1)[0]
    def v(t):
        return float(weights@np.maximum(0.,intercepts+t*slopes))
    # Supporting lines for each affine piece, including intervals with no positive term.
    cut = np.sort(-intercepts/slopes)
    ends = np.r_[lo,cut[(cut>lo)&(cut<hi)],hi]
    for a,b in zip(ends[:-1],ends[1:]):
        j = np.where(intercepts+.5*(a+b)*slopes>0.,weights,0.)
        rows.append((j@intercepts)*e+(j@slopes)*dev-result)
    rows.append(result-v(lo)*e-(v(hi)-v(lo))/(hi-lo)*(dev-lo*e))


def outer(z,first,second,s,t,box,band):
    """Row order is physical, service, optional holding, optional purchase, optional bands."""
    b = physical.system(first,second,box,'installed',s,t)
    f1,f2,v1,v2 = [expand(b[k],BASE)*z['Q'] for k in ('f1','f2','v1','v2')]
    E = np.eye(BASE)
    e = E[-1]
    U1,U2,agg = E[D-1:D+7],E[D+7:D+15],E[D+15:-1]
    cap1,cap2,low,high = (z['Q']*v for v in physical_limits(first,second,s))
    a,d,u,k = (z[l] for l in ('loss','share','u','k_stock'))
    require(a==.99 and min(d,u,k)>0. and
            np.all(cap1>=z['flex1']-1.e-11) and np.all(cap2>=z['flex2'][s]-1.e-11),
            'Real units and installed upper bounds')
    cap1,cap2 = np.maximum(cap1,z['flex1']),np.maximum(cap2,z['flex2'][s])
    mass = z['prob']*z['M_I']
    mass1 = z['prob1']*z['M_I1']
    m = mass1.sum(1)
    service = []
    disburse = np.empty_like(U1)
    others = iter(agg)
    for i in range(8):
        intercept = u*(d*z['q_point1'][i]-a*z['free'])
        hinge(service,intercept*e+u*d*f1[i],U1[i],intercept,intercept+u*d*cap1[i])
        if i!=s:
            intercepts = u*(d*(z['q_point2'][i]+z['flex2'][i])-a*z['free1'][i])
            disburse[i] = next(others)
            weighted_hinges(service,v1[i],disburse[i],intercepts,np.full(8,-u*a),
                             mass1[i],low[i],high[i])
    for j in range(8):
        intercept = u*(d*z['q_point2'][s,j]-a*z['free1'][s])
        hinge(service,intercept*e+u*d*f2[j]-u*a*v1[s],U2[j],intercept-u*a*high[s],
              intercept+u*d*cap2[j]-u*a*low[s])
    disburse[s] = mass1[s]@U2
    deltaU = U1-z['U1'][:,None]*e
    delta2 = disburse-(mass1*z['U2']).sum(1)[:,None]*e
    price = z['E18']*e - mass@(a*(1.-d)*deltaU+k*v1)
    # Every first-date stock change survives on each of its own descendants.
    tail = a*m[:,None]*v1
    tail[s] = mass1[s]@v2
    next_price = (z['E181'][:,None]*e-d*deltaU-a*(1.-d)*delta2+
                  (z['storage_quadratic']+k+k*m[:,None])*v1-k*tail)
    tau = TOL*min(1.,z['pref'])
    eps = TOL*min(1.,z['qref'])
    held = [-price-tau*e,*(-next_price-tau*e)]
    if z['free']>eps:
        held.append(price-tau*e)
    # On I<=eps, drop nonnegative service values and I' from the gradient.
    # On I>eps the projection itself implies g<=tau. Take the larger upper bound.
    cap = (z['P1']+z['storage_linear']-k*z['free']-a*(mass1*z['P2']).sum(1)
           +(z['storage_quadratic']+k+k*m)*eps)
    held.extend(next_price-np.maximum(tau,cap)[:,None]*e)
    buyer = purchase_rows(z,s,f1,f2,deltaU,cap1,cap2)
    return dict(physical=b['rows'],band=band@b['head'],service=np.array(service),
                owner=np.array(held),buyer=buyer,balance=b,uncertain=int(np.sum(cap>tau)))


def purchase_rows(z,s,f1,f2,deltaU,cap1,cap2):
    center = order.identity(z)
    v = order.envelopes(z,s,cap1,cap2)
    unit = np.eye(FULL)
    h = unit[BASE-1:-1]
    e = unit[-1]
    f = expand(np.vstack([f1,f2]),FULL)
    rows = [h-v['hi_slope'][:,None]*f-v['hi_constant'][:,None]*e]
    for g,c in zip(v['lo_slope'].T,v['lo_constant'].T,strict=True):
        rows.append(g[:,None]*f+c[:,None]*e-h)
    fis = z['prob']*z['M_D']
    fis2 = z['prob1'][s]*z['M_D1'][s]
    a,l,r = z['loss'],z['late'],z['pickup_r']
    previous = np.concatenate([z['alpha_c']*z['pb'+p]*z['yb'+p]/z['picked'+p]
                               if p=='1' else z['alpha_c']*z['pb2'][s]*z['yb2'][s]/z['picked2'][s]
                               for p in ('1','2')])
    coef = np.r_[(1.-l-r)*fis,(l+a*r)*fis[s]*fis2]
    xi = center['xi']*e-coef@(h-previous[:,None]*e)
    xi -= l*z['advance_share']/a*z['share']*(fis@expand(deltaU,FULL))
    rows += [xi-center['tol']*e,-xi-center['tol']*e]
    return np.vstack(rows)


def stack(r,owner,buyer,band):
    n = FULL if buyer else BASE
    seq = [r['physical'],r['service']]
    if band:
        seq.append(r['band'])
    if owner:
        seq.append(r['owner'])
    if buyer:
        seq.append(r['buyer'])
    return np.vstack([expand(a,n) for a in seq])
