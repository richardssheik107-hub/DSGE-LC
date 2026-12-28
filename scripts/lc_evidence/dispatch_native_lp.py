"""#707. Independent native-tonnage LP for the three-route transfer bound."""
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import require


FILES = [Path(__file__).resolve(),Path(__file__).with_name('record.py').resolve()]
TOL = 1.e-10


def _finite(value, shapes):
    a = np.asarray(value)
    require(a.shape in shapes and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real native-tonnage inputs')
    a = a.astype(float,copy=False)
    require(np.isfinite(a).all(),'Inputs must fit in binary64')
    return a


def _certificate(A, rhs, bounds, objective, result):
    """Check native constraints and a box-minimized Lagrangian in exact arithmetic."""
    tol = Fraction(TOL)
    y = np.asarray(result.x)
    dual = np.asarray(result.ineqlin.marginals)
    require(y.shape==(6,) and np.isfinite(y).all() and dual.shape==(len(rhs),)
            and np.isfinite(dual).all() and (dual<=TOL).all() and np.isfinite(result.fun),
            'Finite primal and inequality-multiplier witnesses')
    native = list(map(Fraction,y.tolist()))
    matrix = A.astype(int).tolist()
    require(all(lo-tol<=x<=hi+tol for x,(lo,hi) in zip(native,bounds,strict=True))
            and all(sum(a*x for a,x in zip(row,native,strict=True))<=b+tol
                    for row,b in zip(matrix,rhs,strict=True)), 'Recomputed native primal constraints')
    primal = sum(native[3:])
    require(abs(primal-Fraction(float(result.fun)))<=tol,'Recomputed transfer objective')

    # For Az <= b in a minimization, lambda <= 0 supplies a lower bound.
    # Minimize the remaining linear term exactly over the true finite box.
    # This does not rely on the solver's reported reduced costs or dual gap.
    lam = [min(Fraction(float(d)),Fraction(0)) for d in dual]
    slope = [c-sum(a*d for a,d in zip(column,lam,strict=True))
             for c,column in zip(objective.tolist(),zip(*matrix,strict=True),strict=True)]
    lower = sum(b*d for b,d in zip(rhs,lam,strict=True)) + sum(
        s*(lo if s>=0 else hi) for s,(lo,hi) in zip(slope,bounds,strict=True))
    require(abs(primal-lower)<=tol,'Primal and independently rebuilt dual must agree in tonnes')
    return float(max(primal,0))


def solve(lo, hi, t, u, r, c, w, B):
    """Return the minimum sum of transfers, or None for an infeasible LP."""
    lo,hi,t,u,r,w = [_finite(a,((3,),(1,3))).reshape(3) for a in (lo,hi,t,u,r,w)]
    c,B = [float(_finite(a,((),))) for a in (c,B)]
    require((lo>0.).all() and (hi>=lo).all() and (t>0.).all()
            and min(u.min(),r.min(),w.min(),c,B)>=0., 'Ordered bounds and nonnegative native capacity')

    eye = np.eye(3)
    excess = np.column_stack((eye,-eye))
    objective = np.r_[np.zeros(3,dtype=int),np.ones(3,dtype=int)]
    A = np.vstack((-excess,excess,excess,objective,[-1.,-1.,-1.,0.,0.,0.]))
    T,U,R = [list(map(Fraction,a.tolist())) for a in (t,u,r)]
    rhs = [-z for z in T]+[a+b for a,b in zip(T,U,strict=True)]+[a+b for a,b in zip(T,R,strict=True)]
    rhs.extend([Fraction(c),-Fraction(B)])
    bounds = list(zip(lo,hi,strict=True))+[(0.,cap) for cap in w]
    try:
        numeric_rhs = [float(b) for b in rhs]
    except OverflowError as exc:
        raise ValueError('Native constraints must fit in binary64') from exc
    result = linprog(objective,A_ub=A,b_ub=numeric_rhs,bounds=bounds,method='highs-ds',
                     options={'primal_feasibility_tolerance':TOL,'dual_feasibility_tolerance':TOL})
    if result.status==2:
        return None
    require(result.status==0 and result.success,'A definite HiGHS solution or infeasibility is required')
    exact_bounds = [(Fraction(float(a)),Fraction(float(b))) for a,b in bounds]
    return _certificate(A,rhs,exact_bounds,objective,result)
