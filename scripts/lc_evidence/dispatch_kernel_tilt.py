"""#788. Minimum conditional spread of a nonnegative pricing kernel on equal-mass states."""
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_kernel_bound_20261229.json'
FILES = [REG,Path(__file__).resolve()]
EPS = 1.e-11
CAP = 1.e-9
BAND = .01


def nearest(s,lo,hi):
    """Return the projection of uniform weights on an interval of admissible payoffs.

    SDF units are divided by their physical mean. Equal-payoff duplicates must have
    the same weight. Zeros give a closed outer bound, including boundary prices.
    """
    s = np.asarray(s,dtype=float)
    require(s.ndim==1 and s.size>=2 and np.isfinite(s).all() and s.min()>0. and
            np.isfinite([lo,hi]).all() and lo>0.,'Strictly positive finite returns and target')
    a,b = max(lo,s.min()),min(hi,s.max())
    if a>b+EPS:
        return None
    n = len(s)
    mu = float(s.mean())
    y = float(np.clip(min(b,max(a,mu)),s.min(),s.max()))
    if abs(y-mu)<=1.e-14:
        w = np.full(n,1./n)
    elif y==s.min() or y==s.max():
        w = (s==y).astype(float)
        w /= w.sum()
    else:
        # The equality-constrained solution is affine on its positive set.
        # If y<mu, truncate the right tail. For y>mu truncate the left.
        x = (s-mu)*np.sign(y-mu)
        scale = np.max(abs(x))
        x /= scale
        aim = abs(y-mu)/scale
        active = np.ones(n,dtype=bool)
        for _ in range(n):
            center = x[active].mean()
            dx = x-center
            sq = dx[active]@dx[active]
            require(sq>0.,'Distinct active outcomes for an interior target')
            slope = (aim-center)/sq
            raw = 1./int(active.sum())+slope*dx
            if raw[active].min()>=-2.e-13:
                require(not (~active).any() or raw[~active].max()<=EPS,'Inactive state inequalities')
                w = np.maximum(0.,raw)
                w[~active] = 0.
                break
            active &= raw>0.
        else:
            raise ValueError('No projection')
    value = float(w@s)
    cv = float(np.linalg.norm(n*w-1.)/np.sqrt(n))
    require(np.isfinite(w).all() and w.min()>=0. and abs(w.sum()-1.)<=EPS
            and abs(value-y)<=EPS and lo-2*EPS<=value<=hi+2*EPS
            and abs(value-mu)<=cv*float(s.std())+EPS,'Moment, mass and variance bound')
    return dict(value=value,cv=cv,zeros=int((w==0.).sum()),p=w.tolist())


def check():
    require(read(REG)['tolerances']==dict(basis=BAND,ratio=EPS,numerical=1.e-8,cv=CAP),
            'Predeclared numerical thresholds')
