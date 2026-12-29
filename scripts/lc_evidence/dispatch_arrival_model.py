"""#815. One-step advance selection of usable own-route spodumene arrivals."""
from pathlib import Path

import numpy as np

from . import dispatch_arrival_schur as schur, dispatch_model, live_continuation
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_arrival_trial_20261229.json'
SPEC = read(REG)
WIDTHS = schur.WIDTHS
FILES = list(dict.fromkeys([*schur.FILES,*dispatch_model.FILES,*live_continuation.FILES,
                            REG,Path(__file__).resolve()]))


def posted(m,future):
    """The common parent order implied by the original downstream states of the tree."""
    weights = future['consumption'][:,1].reshape(-1,8)**(-m.p.gamma[1])
    implied = 1.+future['raw_rho'][:,0].reshape(-1,8)/m.kR
    return (weights*implied).sum(axis=1)/weights.sum(axis=1)


def apply_receipt(m,z,r,level):
    """Rho is the scarcity value, not the marginal bill on a fixed receipt."""
    buy = z['raw_buy'].copy()
    buy[:,0] = (1.-level)*buy[:,0]+level*r
    end = z['raw_start']+buy-z['raw_use']
    cost = .5*(m.kR*(buy-1.)**2 + m.kB*end**2)@m.feed0
    delta = cost-z['raw_cost']
    bonds = z['next_bonds'].copy()
    change = delta/z['bond_price']
    bonds[:,1] -= change
    bonds[:,3] += change
    for k in ('line_expense','cq','dispatch_cost'):
        z[k] = z[k]+delta
    z.update(raw_buy=buy,raw_end=end,raw_cost=cost,next_bonds=bonds,
             raw_bond_sum=z['raw_bond_sum']-change)
    return z


def residual_post(m,z,children,scaled):
    """One dated innovation average per parent. Only production bears both bills."""
    n = len(z['q'])
    c = z['consumption'][:,1,None]
    d = children['consumption'][:,1].reshape(n,8)
    require(min(c.real.min(),d.real.min())>0.,'Positive producer consumption')
    M = m.p.beta*(c/d)**m.p.gamma[1]
    gradient = m.kR*(z['posted_sc'][:,None]-1.)-children['raw_rho'][:,0].reshape(n,8)
    return np.mean(M*gradient,axis=1)/(m.kR if scaled else 1.)


def layout(x,v):
    schur._layout(x,v)


class Arrival:
    measure = live_continuation.Continuation.measure
    eliminate = schur.eliminate
    trial = schur.trial

    def __init__(self,inner,level):
        m = inner.m
        require((inner.ix,inner.mode,inner.lam,inner.ns,inner.nu)==(1,'near',1.,27,32)
                and m.storage and (m.e,m.late,m.pickup_r,m.flex_k)==(.25,.25,.09375,m.u)
                and m.title_excluded==0. and m.kR>0. and m.kB>0. and 0.<=level<=1.
                and np.array_equal(m.prob,np.full(16,1./16))
                and np.array_equal(inner.prob,np.full(8,.125)), 'BOTH D tree with paired signs')
        self.inner,self.m,self.level = inner,m,level
        self.adjust,self.residual = inner.adjust,inner.residual
        self.start = inner.s[None].copy()

    def seed(self,X,V):
        controls = [a.copy() for a in V]
        for j in range(3):
            future = self.inner.allocation(X[j+1],V[j+1])
            r = posted(self.m,future)
            require(np.min(r)>0.,'Original kernel interior posting')
            controls[j] = np.column_stack((V[j],r))
        return controls

    def allocation(self,x,v):
        require((x.shape[1],v.shape[1]) in WIDTHS and len(x)==len(v),'Dated receipt controls')
        # The original dual reallocation is kept until after all six cells
        # have been priced. The booking changes only actual units and cash.
        kind = np.result_type(x,v,float)
        z = self.inner.allocation(x[:,:27].astype(kind,copy=False),v[:,:32].astype(kind,copy=False))
        if x.shape[1]==28:
            apply_receipt(self.m,z,x[:,27],self.level)
        if v.shape[1]==33:
            z['posted_sc'] = v[:,32]
        return z

    def move(self,x,z):
        y = self.inner.move(x[:,:27].astype(np.result_type(x,z['raw_end']),copy=False),z)
        if 'posted_sc' in z:
            order = z['posted_sc']
            return np.concatenate((y,np.broadcast_to(order[:,None,None],(len(x),8,1))),axis=2)
        return y

    def equations(self,x,z,children,scaled):
        base = self.inner.equations(x[:,:27],z,children,scaled)
        if 'posted_sc' in z:
            return np.column_stack((base,residual_post(self.m,z,children,scaled)))
        return base

    def init(self,depth,v):
        require(depth==4 and len(v)==5, 'Only original D horizon')
        x = [self.start.copy()]
        for j in range(4):
            next_state = self.move(x[-1],self.allocation(x[-1],v[j]))
            x.append(next_state.reshape(-1,WIDTHS[j+1][0]))
        layout(x,v)
        return x,list(v)

    def state(self,v):
        return self.init(4,v)[0]
