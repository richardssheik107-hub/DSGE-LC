"""Symmetric multi-owner wealth charts for the frozen full-economy policy."""
from pathlib import Path

import numpy as np

from . import wealth_atlas_centers as centers, wealth_tail_blend as blend
from .record import close,digest,read,require

runs = centers.prior.runs
wt = runs.wt
FILES = list(dict.fromkeys([*centers.FILES,*blend.FILES,blend.review.OUT,Path(__file__).resolve()]))
PLAN = dict(centers=centers.PLAN,span=[.25,.75],degree=5,repeats=3,
            share='Projection in consumption-annuity units, weights C2 in inherited wealth. '
                  'Exact primary inside one quarter. A single outer chart after three quarters. '
                  'Sign reversal exchanges the outer weights.')


def direction(m):
    """Weighted projection of inherited debt changes, using all non-financial owners."""
    c = np.asarray(m.c0.consumption)
    move = centers.shift_vector(c,m.p.beta)[:3]
    vector = move/c[:3]**2
    return vector/(vector@move)


def scores(m,x):
    return (x[:,11:14]-m.base[11:14])@direction(m)


def shares(v):
    def H(t):
        return t**3*(10+t*(6*t-15))
    lo,hi = PLAN['span']
    u = (np.abs(v)-lo)/(hi-lo)
    # Cap only the blend weight, never the input to any policy or transition.
    a = np.where(u<=0,0.,np.where(u>=1,1.,np.where(u<=.5,H(u),1-H(1-u))))
    return np.column_stack([1-a,np.where(v>0,a,0.),np.where(v<0,a,0.)])


class Atlas(wt.rat.Frozen):
    def __init__(self,primary,borrow,save):
        m = primary.m
        super().__init__(m,False)
        self.policies = primary,borrow,save
        for item,sign in zip(self.policies,[0,1,-1],strict=True):
            b = item.m
            close(float(scores(m,b.base[None])[0]),sign,1.e-12)
            close(b.c0.spot,b.base[16],1.e-13)
            require(b.p==m.p and m.qref==b.qref and m.pref==b.pref and
                    m.change==b.change and m.chi==b.chi and m.kI==b.kI and m.theta==b.theta and
                    getattr(b,'ded',None)==getattr(m,'ded',None),'Economic parameters')
        self.project = direction(m)

    def adjusted(self,x):
        """Level-space interpolation. A separate chart origin but one common settlement."""
        v = (x[:,11:14]-self.m.base[11:14])@self.project
        weights = shares(v)
        pieces = []
        for p,weight in zip(self.policies,weights.T,strict=True):
            if np.all(weight==1):
                return p.adjusted(x)
            idx = np.flatnonzero(weight>0)
            if not len(idx):
                continue
            u = x[idx]
            z,first = blend.mapping(p.m,u)
            old = u[:,16,None]
            h0 = p.base[14:16]
            point = first+h0*(p.base[16]-old)/p.widths[12:14]
            extra = (u[:,14:16]-h0)/p.widths[12:14]
            pieces.append((p,idx,weight[idx,None],z,point,extra))
        spot = x[:,16:17]
        for _ in range(PLAN['repeats']):
            trial = np.zeros((len(x),1))
            for p,i,w,z,point,extra in pieces:
                z[:,11:13] = point+extra*(spot[i]-x[i,16,None])
                trial[i] += w*p.c0.spot*(1+p.evaluate(z,True))
            spot = trial
        y = np.zeros((len(x),self.npositive))
        h = np.zeros((len(x),3))
        error = np.zeros((len(x),2))
        for p,i,w,z,point,extra in pieces:
            z[:,11:13] = point+extra*(spot[i]-x[i,16,None])
            b = p.evaluate(z)
            y[i] += w*p.positive_anchor*(1+b[:,:self.npositive])
            h[i,:2] += w*(p.base[14:16]+b[:,self.npositive:])
        for p,i,w,z,point,extra in pieces:
            diff = (z[:,11:13]-point-extra*(y[i,4,None]-x[i,16,None]))*p.widths[12:14]
            error[i] = np.maximum(error[i],abs(diff))
        h[:,2] = -h[:,:2].sum(1)
        return y,h,error


def ids(rule):
    return [runs.table_signature(item.tables) for item in rule.policies]


def load(version,root,old,charts):
    require(version in centers.PLAN['versions'],'Version')
    m,initial,primary = runs.module(version).frozen(version,root/'政策',old)
    base = blend.review.validate(read(blend.review.OUT))['cases'][version]
    require(primary==base['policy'] and np.array_equal(m.eps,-m.eps[::-1]),'Primary')
    policies = [wt.Rule(m)]
    meta = dict(primary=primary,extra={})
    for side in centers.PLAN['sides']:
        file = charts/version/side/'order6.npz'
        local = centers.engine(version,side).load(file)
        require(len(local.real)==6 and len(local.hedges)==5,'Order')
        policies.append(wt.Rule(local))
        info = read(file.with_suffix('.json'))
        require(info['order']==6 and len(info['history'])==5,'Chart history')
        meta['extra'][side] = dict(hash=digest(file),history=info['history'],steady=local.anchor_check,
                                   bonds=local.s0.bonds.tolist(),consumption=local.c0.consumption.tolist(),
                                   output=float(local.c0.q))
    rule = Atlas(*policies)
    meta.update(tables=ids(rule),series=[p.meta for p in rule.policies],
                direction=rule.project.tolist(),origin=m.base[11:14].tolist())
    require(meta['tables'][0]==base['transformed'] and digest(initial)==primary,'Original coefficients')
    return m,rule,meta
