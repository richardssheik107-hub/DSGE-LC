"""#654. Uniform leaf initialization without retaining a dense terminal policy Jacobian."""
from pathlib import Path
import numpy as np
from .record import require

FILES = [Path(__file__).resolve()]
TOL = 1.e-10


def errors(t,x,v):
    out = np.empty(len(x))
    for start in range(0,len(x),1024):
        s = slice(start,start+1024)
        raw,scaled = (t.residual(x[s],v[s],scaled=scale) for scale in (False,True))
        require(raw.shape==scaled.shape==v[s].shape and np.isrealobj(raw) and np.isrealobj(scaled)
                and np.isfinite(raw).all() and np.isfinite(scaled).all(),'Finite full leaf equations')
        out[s] = np.maximum(abs(raw).max(1),abs(scaled).max(1))
    return out


def initialize(t,x,v):
    require(x.ndim==v.ndim==2 and len(x)==len(v)>0 and np.isfinite(x).all() and np.isfinite(v).all()
            and v.dtype.kind=='f','Finite aligned terminal states and real controls')
    w = v.copy()
    e = errors(t,x,w)
    init = float(e.max())
    active = [int((e>TOL).sum())]
    steps = []
    stop = 'cap'
    for _ in range(18):
        ids = np.flatnonzero(e>TOL)
        if not len(ids):
            break
        # In the isolated leaf problem inherited states do not move. The affine
        # column is the exact canonical step. No reduced mask is passed to Schur.
        g = np.empty_like(w[ids])
        for i in range(0,len(ids),84):
            sl = slice(i,i+84)
            group = ids[sl]
            g[sl],_h = t.block(x[group],w[group],None)
        require(np.isfinite(g).all(),'Finite leaf Newton step')
        for j in range(11):
            alpha = 2.**(-j)
            try:
                trial = w[ids]+alpha*g
                after = errors(t,x[ids],trial)
            except (ValueError,ArithmeticError,RuntimeWarning):
                continue
            if after.max()<e.max():
                w[ids] = trial
                e[ids] = after
                active.append(int((e>TOL).sum()))
                steps.append(alpha)
                break
        else:
            stop='backtrack'
            break
    final = errors(t,x,w)
    np.testing.assert_allclose(e,final,atol=1.e-12,rtol=0.)
    count = int((final>TOL).sum())
    require(count==active[-1],'Common stopping decision after complete rescan')
    return w,dict(nodes=len(v),initial=init,steps=steps,active=active,limit=float(final.max()),
                  converged=count==0,stop='internal' if not count else stop)
