"""#659. Re-solve a forest after a one-off right to delay unmade first lots."""
from pathlib import Path
import numpy as np
from . import (dispatch_defer_inputs as inputs, dispatch_defer_schur as blocks, live_cap,
               live_continuation as cont, dispatch_model as model)
from .record import ROOT, require, read

REG=ROOT/'references/lc_evidence_dispatch_defer_20261228.json'
FILES=list(dict.fromkeys([*inputs.FILES,*blocks.FILES,*cont.FILES,*model.FILES,REG,Path(__file__).resolve()]))
PLAN=read(REG)


def kkt(m,x,z,f,weights,scaled):
    n=len(x)
    p=m.p
    def h(a):
        return p.alpha_c*a['pb']*a['yb']/a['picked']-a['point_price']
    disc=p.beta*(f['consumption'][:,2].reshape(n,-1)/z['consumption'][:,None,2])**-p.gamma[2]
    g=h(z)-(disc*h(f).reshape(n,-1))@weights
    ceiling=(1.-m.e)*(1.-m.late)*x[:,5]
    q,u,c=z['defer'],ceiling,g
    if scaled:
        q,u,c=q/m.qref,u/m.qref,c/m.pref
    # max(q-u, min(q, c)). The chosen complex value keeps its derivative.
    r=np.where(q.real<c.real,q,c)
    return np.where((q-u).real>r.real,q-u,r)


def opening(t,x,v,j):
    """Propagate the lower collateral extreme across the unchanged pre-news history."""
    p=t.m.p
    sigma=p.shock_scales[3]
    rho=p.shock_persistence[3]
    require(rho>=0. and sigma>0. and j in (1,2) and len(x)==len(v)==5,'Original target clock')
    low=x[0].copy()
    low[:,3]-=2.*sigma
    correction=2.*sigma
    for i in range(j):
        low=t.m.successors(low,t.allocation(low,v[i]))[:,::2].reshape(-1,27)
        correction=rho*correction+2.*sigma
        delta=np.zeros_like(low)
        delta[:,3]=correction
        np.testing.assert_allclose(x[i+1]-low,delta,rtol=0.,atol=1.e-10)
    return low


class Forest:
    """Root controls append u/qref. Only the immediate successor inherits physical u."""
    measure=cont.Continuation.measure
    correct=cont.Continuation.correct
    eliminate=blocks.eliminate
    trial=blocks.trial

    def __init__(self,t,x,v,j):
        self.inner=t
        self.m=t.m
        self.adjust=t.adjust
        self.id=t.id
        self.lam=t.lam
        require(t.lam==1. and t.nu==32 and t.ns==27 and self.m.pickup_r==.09375
                and self.m.e==self.m.late==.25 and t.clock is self.m,'Signed BOTH experiment')
        self.lower=opening(t,x,v,j)
        self.start=x[j].copy()
        self.seed=[np.column_stack((v[j],np.zeros(len(v[j])))),*v[j+1:]]
        self.residual=t.residual

    def allocation(self,x,v):
        n=len(x)
        first=v.shape[1]==33
        require(x.shape==(n,27+int(not first and x.shape[1]==28)) and v.shape==(n,32+int(first)),
                'Known state and decision coordinates')
        m=self.m
        if not first and x.shape[1]==27:
            z=self.inner.allocation(x,v)
            z.update(defer=np.zeros_like(z['q']),backlog=np.zeros_like(z['q']))
            return z
        u=v[:,32]*m.qref if first else np.zeros_like(v[:,0])
        b=np.zeros_like(u) if first else x[:,27]
        shifted=b-u
        real=x[:,:27]
        proxy=real.copy()
        proxy[:,19]+=shifted/(1.-m.e)
        y=m.positive_anchor*np.exp(v[:,:self.inner.n])
        positions=v[:,self.inner.n:26]
        h=np.column_stack((positions,-positions.sum(1)))
        # Bypass only the installed #605 adaptation, apply it exactly once using
        # real orders, after revising unmade tons and today's production invoices.
        z=type(m).recover(m,proxy,y,h)
        z['due']=real[:,19]+shifted
        model.adapt(m,real,z)
        z.update(defer=u,backlog=b,due=real[:,19],physical_delivery=z['ds']+real[:,19]+shifted)
        if first:
            z['option']=np.ones_like(u)
        return live_cap.dispatch(m,z,v[:,26:32]*m.c0.spot)

    def move(self,x,z):
        a=self.inner.move(x[:,:27],z)
        if 'option' in z:
            return np.concatenate((a,np.broadcast_to(z['defer'][:,None,None],(*a.shape[:2],1))),axis=2)
        return a

    def equations(self,x,z,future,scaled,full=False):
        state=x[:,:27]
        if full:
            # The 16-way direct uncompressed equations and all slack conditions
            # are checked independently. Only on the paired support can each
            # half also use the signed eight-way kernel.
            halves=({k:a[i::2] for k,a in future.items()} for i in (0,1))
            a,b=(self.inner.equations(state,z,f,scaled) for f in halves)
            r=.5*(a+b)
        else:
            r=self.inner.equations(state,z,future,scaled)
        if 'option' in z:
            prob=self.m.prob if full else self.inner.prob
            return np.column_stack((r,kkt(self.m,state,z,future,prob,scaled)))
        return r

    def init(self,depth,prior):
        require(depth in (2,3) and len(prior)==depth+1,'Hold the calendar endpoint fixed')
        x=[self.start.copy()]
        for v in prior[:-1]:
            y=self.move(x[-1],self.allocation(x[-1],v))
            x.append(y.reshape(-1,y.shape[-1]))
        return x,list(prior)
