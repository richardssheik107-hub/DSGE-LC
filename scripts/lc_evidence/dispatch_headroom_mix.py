"""#709. Exact scalar elimination at the original three-route booking mix."""
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve(),Path(__file__).with_name('record.py').resolve()]
MIX_TOL = Fraction(1.e-10)


def _finite(value, shapes):
    a = np.asarray(value)
    require(a.shape in shapes and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real native-tonnage inputs')
    a = a.astype(float,copy=False)
    require(np.isfinite(a).all(),'Inputs must fit in binary64')
    return list(map(Fraction,a.ravel().tolist()))


def project(lo, hi, t, u, r, c, w, B, mix):
    """Return the minimum common transfer level, or None if infeasible.

    Each route's attainable output interval at a is the intersection of
    its market band with its booked flow and the smaller of its two
    headroom limits. The sum of three upper endpoints is the minimum
    of eight affine functions, one for each choice of active endpoint.
    Require every such function to reach B. All feasibility comparisons
    use exact arithmetic on the supplied binary64 components.
    """
    lo,hi,t,u,r,w,mix = [_finite(v,((3,),(1,3))) for v in (lo,hi,t,u,r,w,mix)]
    (c,),(B,) = (_finite(v,((),)) for v in (c,B))
    require(min(*lo,*t,*mix)>0 and min(*u,*r,*w,c,B)>=0
            and abs(sum(mix)-1)<=MIX_TOL,'Positive routes, unit booking mix and nonnegative ceilings')
    if any(a>b for a,b in zip(lo,hi,strict=True)) or sum(hi)<B:
        return None
    base = [g+min(s,f) for g,s,f in zip(t,u,r,strict=True)]
    lower = max([Fraction(0),*((l-b)/m for l,b,m in zip(lo,base,mix,strict=True))])
    upper = min([c,*((h-g)/m for h,g,m in zip(hi,t,mix,strict=True)),
                 *(cap/m for cap,m in zip(w,mix,strict=True))])
    # The all-capped case has zero slope and was checked by sum(hi) >= B.
    for active in product((False,True),repeat=3):
        if any(active):
            intercept = sum(b if use else h for b,h,use in zip(base,hi,active,strict=True))
            slope = sum(m for m,use in zip(mix,active,strict=True) if use)
            lower = max(lower,(B-intercept)/slope)
    return float(lower) if lower<=upper else None
