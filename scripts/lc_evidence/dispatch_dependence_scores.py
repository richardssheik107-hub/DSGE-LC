"""#811. Compare exact two-date energy scores, holding both date laws fixed."""
import numpy as np
from scipy.spatial.distance import cdist, pdist

from .record import require

BLOCKS = {'pq':(0,1), 'four':(0,1,2,3), 'p':(0,), 'q':(1,), 'stock':(2,), 'basis':(3,)}
EPS = 1.e-10
TIE = 1.e-12


def cumulative(a):
    """Convert two growth reports to levels relative to one origin. No basis sum."""
    require(a.shape[-2:]==(2,4) and np.isfinite(a).all(), 'Two successive market vectors')
    y = a.copy()
    y[...,1,:3] += y[...,0,:3]
    return y


def cloud(x, independent):
    require(x.ndim==5 and x.shape[0]>0 and x.shape[1:4]==(8,8,2)
            and x.shape[-1] in (1,2,4) and np.isfinite(x).all()
            and np.all(x[:,:,:,0]==x[:,:,:1,0]), 'First date cannot depend on second realization')
    n, d = x.shape[0], x.shape[-1]
    if not independent:
        return x.reshape(-1,2,d)
    # Draw the entire first vector together. The entire second vector comes
    # from another complete 8x8 draw, conditional on the very same parent.
    z = np.empty((n,8,64,2,d))
    z[:,:,:,0] = x[:,:,:1,0]
    z[:,:,:,1] = x[:,:,:,1].reshape(n,1,64,d)
    require(np.array_equal(z[:,0,:,1], x[:,:,:,1].reshape(n,64,d))
            and np.array_equal(z[:,:,0,0],x[:,:,0,0]), 'Exactly the two original marginals')
    return z.reshape(-1,2,d)


def energy(values, truth, chunk=640):
    """Pair unordered draws once, including the zero diagonal in the denominator."""
    n = len(values)
    require(chunk>=1 and n>=1 and values.shape[1:]==truth.shape and truth.ndim==2
            and truth.shape[0]==2 and np.isfinite(truth).all() and np.isfinite(values).all(),
            'Truth and distribution')
    x = values.reshape(n,-1)
    distance = np.linalg.norm(x-truth.ravel(),axis=1).mean()
    s = 0.
    for a in range(0,n,chunk):
        b = x[a:a+chunk]
        s += pdist(b).sum()
        # The distance matrix is never materialised for the entire product.
        for k in range(0,a,4*chunk):
            s += cdist(b,x[k:min(a,k+4*chunk)]).sum()
    return np.array([distance,s/n**2])


def variogram(z,y):
    """Only cross-date coordinate pairs, no doubling of symmetric terms."""
    observed = np.abs(y[0,:,None]-y[1,None,:])
    expected = np.abs(z[:,0,:,None]-z[:,1,None,:]).mean(0)
    return float(np.sum((expected-observed)**2))


def audit(x,y,check):
    result = {}
    for label,cols in BLOCKS.items():
        a,b = x[...,list(cols)], y[:,list(cols)]
        arms = {}
        for alternative,key in enumerate(('tree','product')):
            z = cloud(a,bool(alternative))
            raw = energy(z,b)
            other = check(a,b,bool(alternative))
            diff = float(np.max(abs(other-raw)))
            require(diff<=EPS and raw[0]>=raw[1]-EPS, 'Direct and horizon-block energies')
            arms[key] = dict(distance=float(raw[0]),half=float(raw[1]),
                             score=float(raw[0]-raw[1]),variogram=variogram(z,b),check=diff)
        result[label] = dict(**arms,zero=float(np.linalg.norm(b)))
    return result


def contrast(u,days,starts,prev):
    require(len(u)==len(starts)>0 and np.isfinite(u).all()
            and all(days[i]==prev(days[i+1]) for i in starts), 'Windows on calendar')
    def delete_span(base):
        masks = [(prev(days[i]),days[i],days[i+1])[0 if base else 1:] for i in starts]
        points = sorted(set().union(*masks))
        estimates = [float(np.mean([v for v,t in zip(u,masks,strict=True) if d not in t]))
                     for d in points]
        return [min(estimates),max(estimates)]
    targets = delete_span(False)
    return dict(difference=float(u.mean()),wins=int(sum(u < -TIE)),ties=int(sum(abs(u)<=TIE)),
                losses=int(sum(u > TIE)),leave_month=targets,leave_with_base=delete_span(True),
                stable=bool(u.mean() < -TIE and targets[1] < -TIE))


def summary(rows,days,starts,prev):
    out = {}
    for block in BLOCKS:
        data = [r[block] for r in rows]
        arms = {}
        for k in ('tree','product'):
            arms[k] = {m:float(np.mean([q[k][m] for q in data]))
                       for m in ('score','distance','half','variogram')}
        row = dict(**arms,zero=float(np.mean([r['zero'] for r in data])),
                   diff=max(r[k]['check'] for r in data for k in arms))
        for m in ('score','variogram'):
            u = np.array([q['tree'][m]-q['product'][m] for q in data])
            row[m] = contrast(u,days,starts,prev)
        out[block] = row
    return out
