"""#804. Same shock nodes, quotes, issuer horizons and original pricing kernels."""
from pathlib import Path
import numpy as np

from . import dispatch_pool_report as trial
from .record import require


fit = trial.fit
audit = fit.audit
FILES = [*trial.FILES,trial.PUBLIC,Path(__file__).resolve()]
T = 1.e-8
EPS = 1.e-10
CHANNELS = ('current','expected','kernel','position')
SHIFTS = ('current','mean_log','jensen','premium')


def close(x,y,reason,tol=EPS):
    require(np.shape(x)==np.shape(y) and np.max(abs(np.asarray(x)-y))<=tol,reason)


def position(h,limit):
    require(np.isfinite(h).all() and limit>T and np.max(abs(h))<=limit+T,'Admissible positions')
    return (h>=limit-T).astype(int)-(h<=-limit+T).astype(int)


def rates(P,F,Y,weights):
    """A conditional arithmetic price mean, the geometric term and forward wedge."""
    n = len(P)
    require(P.shape==F.shape==(n,) and Y.shape==weights.shape==(n,16) and n>0
            and min(P.min(),F.min(),Y.min(),weights.min())>0.
            and all(np.isfinite(v).all() for v in (P,F,Y,weights)),'Positive settlement and kernel')
    close(weights.sum(1),np.ones(n),'Conditional investor masses')
    avg = Y.mean(1)
    val = np.sum(Y*weights,axis=1)
    m = np.log(Y/P[:,None]).mean(1)
    g = np.log(avg/P)
    w = np.log(avg/F)
    b = np.log(F/P)
    close(b,g-w,'Log basis identity')
    close(F-P,avg-P-(avg-F),'Dollar quote identity')
    require(np.min(g-m)>=-EPS,'Jensen gap')
    return dict(P=P,F=F,Y=Y,weight=weights,avg=avg,val=val,m=m,g=g,w=w,b=b,
                jensen=g-m,spread=F-P,premium=avg-F)


def node(t,x,v,j):
    z = t.allocation(x[j],v[j])
    n = len(x[j])
    raw = audit.timed.transition(t.core,x[j],z)
    close(raw[:,1::2],x[j+1].reshape(n,8,27),'Retained histories',T)
    f = t.allocation(raw.reshape(n*16,27),np.repeat(v[j+1],2,axis=0))
    P,F,Y = z['spot'],z['forward'],f['spot'].reshape(n,16)
    price,_,disc = audit.risk.pricing(t.m.p,z,f)
    active = position(z['h'],t.core.volume)
    _,checks = audit.risk.intervals(z['h'],price,F,t.volume,t.unit)
    require(max(checks.values())<=T,'Three valuation directions')
    mass = t.m.prob[None,:,None]*t.m.p.beta*(z['consumption'][:,None,1:]/
        f['consumption'].reshape(n,16,4)[:,:,1:])**np.array(t.m.p.gamma)[None,None,1:]
    close(mass,disc,'Full unnormalized SDF law')
    u = mass/mass.sum(1,keepdims=True)
    close(np.sum(u*Y[:,:,None],axis=1),price,'Utility-weighted future prices')
    close(Y[:,::2],Y[:,1::2],'Collateral twins')
    terms = rates(P,F,Y,u[:,:,2])
    close(terms['val'],price[:,2],'Financing price')
    require(np.max(abs((terms['val']-F)[active[:,2]==0]),initial=0.)<=T,'Interior valuation')
    terms.update(h=z['h'],active=active,values=price,regret=max(checks.values()))
    return terms


def signed(t,X,V,key,j):
    origin = t.s
    pair = []
    try:
        for sign in (key['sign'],key['sign']-1):
            t.s = audit.base._opening(t,key,sign)[:27]
            x = t.state(V)
            if sign==key['sign']:
                for u,v in zip(X,x,strict=True):
                    close(u,v,'Original root reconstruction',T)
            pair.append([node(t,x,V,i) for i in (j-1,j)])
    finally:
        t.s = origin
    for a,b in zip(*pair,strict=True):
        for k in a:
            if k!='regret':
                close(a[k],b[k],'Both signed roots with the same conditional contract',T)
    return pair[0]


def cross(d,p):
    """Change in log F by replacing price paths and investor weights in either order."""
    dd,pp = np.log(d['val']),np.log(p['val'])
    dp = np.log(np.sum(d['Y']*p['weight'],axis=1))
    pd = np.log(np.sum(p['Y']*d['weight'],axis=1))
    future = .5*((pd-dd)+(pp-dp))
    tilt = .5*((dp-dd)+(pp-pd))
    constrained = np.log(p['F']/p['val'])-np.log(d['F']/d['val'])
    current = -np.log(p['P']/d['P'])
    basis = p['b']-d['b']
    first = np.column_stack((current,future,tilt,constrained))
    second = np.column_stack((current,np.log(p['Y']/d['Y']).mean(1),
                              p['jensen']-d['jensen'],d['w']-p['w']))
    close(first.sum(1),basis,'Pricing and risk-bearing effects')
    close(second.sum(1),basis,'Log expectation and risk wedge')
    return first,second


def contributions(d,p,target,parts):
    """Return ordered contributions to mean-basis SSE and branch-average SSE."""
    e0,e1 = d['b']-target,p['b']-target
    a = parts.mean(0)*(e0.mean()+e1.mean())
    b = ((e0+e1)[:,None]*parts).mean(0)
    close(a.sum(),e1.mean()**2-e0.mean()**2,'Squared error of date means')
    close(b.sum(),np.mean(e1**2-e0**2),'Mean of branch squared errors')
    return a,b


def average(values):
    a = np.asarray(values)
    require(a.ndim==1 and np.isfinite(a).all(),'One finite vector per quote month')
    return dict(mean=float(a.mean()),absolute=float(abs(a).mean()),square=float(np.mean(a**2)))


def decompose(d,p,truth):
    terms = {}
    for name,key,x in zip(('pricing','wedge'),(CHANNELS,SHIFTS),cross(d,p),strict=True):
        a,b = contributions(d,p,truth,x)
        terms[name] = {k:dict(**average(v),mean_error=float(u),branch_error=float(w))
                       for k,v,u,w in zip(key,x.T,a,b,strict=True)}
    for k in ('b','g','m','jensen','w','premium','spread'):
        terms[k] = average(p[k]-d[k])
    return dict(terms=terms,points=len(d['b']),
                transitions=(d['active']!=p['active']).sum(0).tolist(),
                active_d=(d['active']!=0).sum(0).tolist(),
                active_p=(p['active']!=0).sum(0).tolist(),
                switches=(np.sign(d['h'])!=np.sign(p['h'])).sum(0).tolist(),
                worst=max(float(np.max(d['regret'])),float(np.max(p['regret']))))
