"""Bounds on the local price/quantity response, not on finite nonlinear equilibria."""
import numpy as np
from scipy.optimize import linprog
from .record import require

SETS = {'pair':(8,9), 'real':(1,2), 'pair_real':(1,2,8,9), 'all':(0,1,2,3,8,9)}
TARGET = (0,1,2,3,8,9)


def cone(response):
    """Instant recovery, one month of carry, two months of carry.

    In each first child the convex hull of these three profiles and zero
    includes every decaying exposure with a common geometric persistence.
    """
    z = np.asarray(response, dtype=float)
    require(z.ndim==2 and z.shape[0]==24 and np.isfinite(z).all(), '24 finite columns')
    return z.reshape(3,8,-1).cumsum(0).transpose(1,0,2)


def support(vertices,price):
    a = vertices@price
    return float(np.maximum(a.max(axis=1),0).sum())


def closest(vertices,delta,top=1.):
    """Primal distance and independent support check of a separating direction."""
    A = np.asarray(vertices)*top
    n,k,m = A.shape
    require(delta.shape==(m,) and 0 < top <= 1 and np.isfinite(delta).all(), 'Target and exposure')
    G = A.reshape(n*k,m).T
    u = np.column_stack([np.kron(np.eye(n),np.ones((1,k))),np.zeros(n)])
    c = np.r_[np.zeros(n*k),1.]
    g = np.column_stack([np.vstack([G,-G]),-np.ones(2*m)])
    r = linprog(c,A_ub=np.vstack([g,u]),b_ub=np.r_[delta,-delta,np.ones(n)],
                bounds=(0,None),method='highs',
                options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    require(r.success,'Finite exposure LP')
    v = np.maximum(0,r.x[:-1]).reshape(n,k)
    v /= np.maximum(1.,v.sum(1))[:,None]
    upper = float(max(abs(delta-G@v.ravel())))
    a = r.ineqlin.marginals
    y = a[:m]-a[m:2*m]
    y /= max(1.,sum(abs(y)))
    lower = max(0.,float(delta@y)-support(A,y))
    require(-1.e-10<=upper-lower<=1.e-7,'Control and support certificate agree')
    return lower,upper,y

def bounds(raw,actual,limit=1.,shared=False):
    """Relax separately at each of the 64 addresses; no fitting or deletions."""
    results = {name:[] for name in SETS}
    require(len(raw)==8 and np.asarray(actual).shape==(6,), 'One quote case with all parents')
    best = []
    for row in raw:
        z = np.asarray(row['base'])
        d = np.asarray(row['total'])
        require(z.shape==(8,13) and d.shape==(24,8,13),'Original branch order')
        for j in range(8):
            full = cone(d[:,j,:])
            if shared:
                full = full.sum(0,keepdims=True)
            upper = z[j]+limit*np.maximum(0,full.max(1)).sum(0)
            best.append(upper)
            for name,idx in SETS.items():
                goal = np.array([actual[TARGET.index(i)] for i in idx])
                delta = goal-z[j,list(idx)]
                lo,hi,w = closest(full[:,:,list(idx)],delta,limit)
                results[name].append([float(max(abs(delta))),lo,hi,w.tolist()])
    return results, np.asarray(best)


def table(raw,actual,limit=1.,shared=False):
    stats,best = bounds(raw,actual,limit,shared)
    out = {}
    for name,records in stats.items():
        a,b,c = np.array([r[:3] for r in records]).T
        out[name] = dict(reference=float(min(a)),lower=float(min(b)),upper=float(min(c)),
                         dual_error=float(max(abs(c-b))),not_excluded=int(sum(b<=.01+1.e-10)))
    out['maxima'] = best.max(0)[list(TARGET)].tolist()
    return out
