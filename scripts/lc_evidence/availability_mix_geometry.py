"""Check independent-variance envelopes with explicit finite-dimensional certificates."""
import numpy as np
from scipy.optimize import linprog

from .record import close,require

GUARD = 1.e-9
TOL = 1.e-7
OPT = dict(primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9)


def simplex(x):
    """Normalize the numerical proposal before verifying it from scratch."""
    z = np.maximum(np.asarray(x,float),0.)
    require(np.isfinite(z).all() and z.sum()>0.,'Empty certificate')
    z /= z.sum()
    return [[int(i),float(z[i])] for i in np.flatnonzero(z)]


def weights(x,n):
    a = np.zeros(n)
    for j,t in x:
        require(type(j) is int and 0<=j<n and a[j]==0. and t>0.,'Invalid simplex support')
        a[j] = t
    close(float(a.sum()),1.,1.e-12)
    return a/a.sum()


def support(c,eq,ge):
    """Max c*w on the simplex subject to eq*w=0 and ge*w>=0."""
    E = np.vstack([np.ones(len(c)),*eq])
    g = -np.array(ge) if len(ge) else None
    v = linprog(-c,A_eq=E,b_eq=np.r_[1.,np.zeros(len(eq))],
                A_ub=g,b_ub=np.zeros(len(ge)) if len(ge) else None,method='highs-ds',options=OPT)
    require(v.success,'Linear support solve')
    cert = dict(w=simplex(v.x),e=v.eqlin.marginals[1:].tolist(),
                h=np.maximum(-v.ineqlin.marginals,0.).tolist())
    cert['upper'] = support_check(c,eq,ge,cert)
    return cert


def support_check(c,eq,ge,cert):
    """The affine combination dominates the objective on the feasible set."""
    x = weights(cert['w'],len(c))
    e,h = np.array(cert['e']),np.array(cert['h'])
    require(e.shape==(len(eq),) and h.shape==(len(ge),) and (h>=0.).all(),'Multiplier sign')
    y = c.copy()
    if len(eq):
        require(abs(np.array(eq)@x).max()<TOL,'Inconsistent equality witness')
        y += e@np.array(eq)
    if len(ge):
        require(min(np.array(ge)@x)>-TOL,'Inconsistent sign witness')
        y += h@np.array(ge)
    bound = float(y.max()+GUARD)
    require(np.isfinite(bound) and abs(bound-c@x)<TOL,'Support gap')
    if 'upper' in cert:
        close(cert['upper'],bound,1.e-11)
    return bound


def negative_corr(c,v,eq):
    """Upper bound on a negative c*w/sqrt(v*w), not a claim of attainment.

    If c*w + a*v*w <= -b then the correlation is <= -2*sqrt(a*b).
    Bisection locates a useful positive slope. Only the final inequality
    (not convergence of the chosen slope) is needed for the bound.
    """
    require(max(c)<0. and min(v)>0.,'Expected negative stock covariance')
    lo,hi = 0.,float(max(-c/v))
    best = None
    for _ in range(26):
        slope = .5*(lo+hi)
        cert = support(c+slope*v,eq,[])
        bound = cert['upper']
        if bound<0 and (best is None or slope*bound<best['slope']*best['support']['upper']):
            best = dict(slope=slope,support=cert)
        if bound+slope*(v@weights(cert['w'],len(v)))>0.:
            hi = slope
        else:
            lo = slope
    require(best is not None,'No supporting slope')
    best['upper'] = check_negative(c,v,eq,best)
    return best


def check_negative(c,v,eq,result):
    a = result['slope']
    cap = support_check(c+a*v,eq,[],result['support'])
    require(a>0. and cap<0. and min(v)>0.,'Negative envelope')
    value = float(-2*np.sqrt(-a*cap)+GUARD)
    if 'upper' in result:
        close(result['upper'],value,1.e-11)
    return value


def maximin(matrix):
    """Maximize the weakest signed condition over all variance shares."""
    k,n = matrix.shape
    v = linprog(np.r_[np.zeros(n),-1.],A_ub=np.c_[-matrix,np.ones(k)],b_ub=np.zeros(k),
                A_eq=np.r_[np.ones(n),0.][None],b_eq=[1.],
                bounds=[(0.,None)]*n+[(None,None)],method='highs-ds',options=OPT)
    require(v.success,'Sign solve')
    result = dict(w=simplex(v.x[:-1]),z=simplex(-v.ineqlin.marginals))
    result['bounds'] = check_maximin(matrix,result)
    return result


def check_maximin(matrix,result):
    k,n = matrix.shape
    x,z = weights(result['w'],n),weights(result['z'],k)
    # For every admissible y, min(Ay) <= z'Ay <= max(z'A).
    low = float(min(matrix@x)-GUARD)
    high = float(max(z@matrix)+GUARD)
    require(0.<=high-low<TOL,'Sign certificate gap')
    if 'bounds' in result:
        close(max(abs(np.subtract(result['bounds'],[low,high]))),0.,1.e-11)
    return [low,high]


def transfer(short_p,short_y,long_p,long_y):
    """Squaring the ratio of short and long relative volatilities gives
    (a*w)(b*w)/(c*w), using short-window price-variance shares w.
    At fixed a*w the remaining linear-fractional program reaches its
    maximum with <=2 nonzero weights. Check every edge, including ends.
    """
    require(min(np.r_[short_p,short_y,long_p,long_y])>0.,'Degenerate variance')
    return short_y/short_p,long_p/short_p,long_y/short_p


def edges(a,b,c,level):
    """Maximize (w*a)(w*b)-level*(w*c) on every segment analytically."""
    i,j = np.triu_indices(len(a),1)
    da,db,dc = a[j]-a[i],b[j]-b[i],c[j]-c[i]
    u,v = da*db,a[i]*db+b[i]*da-level*dc
    peak = int(np.argmax(a*b-level*c))
    best = float(a[peak]*b[peak]-level*c[peak])
    x = np.zeros(len(a))
    x[peak] = 1.
    # Convex or affine edges attain maxima at one of their endpoints.
    take = (u<0.) & (v>0.) & (v+2.*u<0.)
    if take.any():
        idx = np.flatnonzero(take)
        s = -.5*v[idx]/u[idx]
        left = i[idx]
        value = (a[left]+s*da[idx])*(b[left]+s*db[idx])-level*(c[left]+s*dc[idx])
        k = int(np.argmax(value))
        if value[k]>best:
            best = float(value[k])
            x[:] = 0.
            x[left[k]],x[j[idx[k]]] = 1.-s[k],s[k]
    return best,x


def time_bound(short_p,short_y,long_p,long_y):
    a,b,c = transfer(short_p,short_y,long_p,long_y)
    lo,hi = float(max(a*b/c)),float(max(a/c)*max(b))
    # Bisection only constructs a witness. The final upper bound is
    # independently checked by the quadratic inequality on all edges.
    for _ in range(45):
        level = .5*(lo+hi)
        if edges(a,b,c,level)[0]>0.:
            lo = level
        else:
            hi = level
    _,x = edges(a,b,c,lo)
    result = dict(upper=float(np.sqrt(hi)+GUARD),w=simplex(x))
    check_time(short_p,short_y,long_p,long_y,result)
    return result


def check_time(short_p,short_y,long_p,long_y,result):
    a,b,c = transfer(short_p,short_y,long_p,long_y)
    x = weights(result['w'],len(a))
    achieved = float(np.sqrt((a@x)*(b@x)/(c@x)))
    high = result['upper']
    require(len(result['w'])<=2 and 0<=high-achieved<TOL and
            edges(a,b,c,high**2)[0]<=0.,'Window bound')
    return achieved
