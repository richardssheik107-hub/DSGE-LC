"""Independent #477 lower and upper bounds via lifetime masses and pairwise LPs.

No direct age-rate coefficients or monthly b variables in this optimization.
"""
from itertools import product
import json

import numpy as np

from .record import require


def atoms(line, direction, routes):
    """Every ordered pair of survival laws has an ordered coupling by quantiles."""
    points,owner = [],[]
    for j,name in enumerate(routes):
        for before,after in product(range(3),repeat=2):
            if not (before or after):
                continue  # zero retention has zero cost and need not exhaust the simplex
            if line!='joint' and name!=line and before!=after:
                continue
            if name==line and (direction=='up' and before>after or direction=='down' and before<after):
                continue
            z = np.zeros((2,4,2))
            z[0,j,:before] = 1.
            z[1,j,:after] = 1.
            points.append(z)
            owner.append(j)
    return np.stack(points),np.eye(4)[:,owner]


def exposures(a, points):
    def volumes(X):
        # Add lots at the two ages using the actual birth month, including April 2025.
        predictions = np.zeros((len(X)+1,len(points)))
        for birth,q in enumerate(X):
            stage = int(birth>=a.split_at)
            predictions[birth:birth+2] += np.einsum('ira,r->ai',points[:,stage],q)
        return predictions[a.pos]
    return volumes(a.low_flow),volumes(a.high_flow)


def eliminate(a, line, direction, band, test, routes):
    """A_i(w) <= b_i <= C_i(w), plus [L,U], with A and C affine in masses w."""
    points,simplex = atoms(line,direction,routes)
    lo,hi = exposures(a,points)
    X,Y = lo/a.qlo[:,None],hi/a.qhi[:,None]
    left,right = a.lo/a.qhi,a.hi/a.qlo
    n = len(left)
    L,U = (np.broadcast_to(x,n) for x in band)
    widen = -np.ones(n) if test!='speed' else np.zeros(n)
    mat = [np.c_[simplex,np.zeros(4)],np.c_[X,np.zeros(n)],np.c_[-Y,widen],np.c_[X,widen]]
    rhs = [np.ones(4),right,U-left,right-L]
    if test!='free':
        require(np.all(L==L[0]) and np.all(U==U[0]), 'Constant support endpoints')
        # Interval selections are Lipschitz iff every left endpoint lies below
        # every right endpoint plus rate times elapsed calendar time.
        i,j = np.where(~np.eye(n,dtype=bool))
        gap = np.abs(a.pos[i]-a.pos[j]) if test=='speed' else np.full(len(i),2)
        mat.append(np.c_[X[j]-Y[i],-gap])
        rhs.append(right[j]-left[i])
    box = np.r_[np.ones(len(points)),max(max(left),max(U))]
    return np.vstack(mat),np.concatenate(rhs),box,points,lo,hi


def check(a, line, direction, band, test, answer, module):
    A,rhs,box,points,lo,hi = eliminate(a,line,direction,band,test,module.route.ROUTES)
    x,y,lower = module.run_lp(A,rhs,box,'highs-ipm')
    d = x[-1]
    w = x[:-1]
    # Independently reconstruct one admissible stock ratio sequence from the
    # interval constraints, including a nonnegative model portion.
    need = (a.lo-hi@w)/a.qhi
    room = (a.hi-lo@w)/a.qlo
    L,U = band
    if test=='speed':
        time = np.abs(np.subtract.outer(a.pos,a.pos))
        b = np.max(np.maximum(L,need)[:,None]-time*d,axis=0)
        shift = 0.
        require(np.max(np.abs(np.diff(b))-d*np.diff(a.pos))<=1.e-9,'Adjacent increments')
    else:
        b = np.maximum(L,need-d)
        if test=='common':
            b = np.full(len(b),b.max())
        shift = d
    require(np.all(b<=np.asarray(U)+1.e-9) and np.all(b>=np.asarray(L)-1.e-9),
            'Reconstructed model component')
    error = max(0.,float(np.max(a.lo-hi@w-a.qhi*(b+shift))),
                float(np.max(lo@w+a.qlo*np.maximum(0.,b-shift)-a.hi)))
    require(error<=module.T and min(room)>=-1.e-9,'Independent direct quantity error')
    # Reprice the original dual, without using the independent optimizer's sign tests.
    H,k,m = module.system(a,line,direction,band,test)
    z = np.array(json.loads(answer['primal']))
    v = np.array(json.loads(answer['dual']))
    require(z.min()>=0 and v.max()<=0 and np.max(H@z-k)<1.e-9,'Stored witnesses')
    charges = v@H
    charges[-1] -= 1.
    corrected = max(0.,float(v@k-np.maximum(charges,0.)@m)-module.P['dual_buffer'])
    require(abs(corrected-float(answer['lower']))<1.e-10,'Stored lower certificate')
    gap = max(abs(d-float(answer['upper'])),abs(lower-corrected))
    require(gap<module.EPS,'Alternative LP disagreement')
    return dict(optimum=float(d),floor=lower,max_gap=float(gap),tonnes=error,
                atoms=json.dumps(w.tolist()),dual=json.dumps(y.tolist()))
