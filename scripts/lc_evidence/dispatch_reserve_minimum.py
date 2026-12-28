"""#679. Minimum incremental staging subject to an own-line ceiling and contractual floors."""
from pathlib import Path
import numpy as np
from . import dispatch_carry_bounds as carry
from .record import require

FILES=[*carry.FILES,Path(__file__).resolve()]


def solve(r):
    """Use exact affine halfspaces and monotone inversion on the feasible interval.

    The minimum gradient must cross its upper threshold, or inventory must
    reach its near-zero face. A minimum-reserve solution is not enough if
    the maximum gradient at that point is already below its lower threshold.
    """
    q,h,s,t,c,f,b=map(r.get,('qlo','qhi','slo','shi','cap','floor','batch'))
    n=len(q)
    for name in (*carry.FIELDS,'batch','maximum'):
        require(np.shape(r[name])==(n,) and np.isfinite(r[name]).all(),'Complete branch inputs')
    require((r['slope']>0).all() and (r['rush']>=0).all() and
            (r['itol']>=0).all() and (r['gtol']>=0).all(),'Stock sign convention')
    C=h if r['ceiling'] is None else r['ceiling']
    require(C.shape==(n,) and np.isfinite(C).all(),'Original quantity ceiling')
    # q* = min(h,C+x/2) must dominate q, batch+x, s-cap and f+x-cap.
    left=np.maximum.reduce([np.zeros(n),2*(q-C),2*(s-c-C)])
    right=np.minimum.reduce([r['maximum'],t-f,h-b,2*(C-b),h+c-f,2*(C+c-f)])
    domain=(q<=h)&(s<=t)&(s<=h+c)&(r['plo']<=r['phi'])&(left<=right)
    right=np.maximum(right,left)

    def gap(p,Q,S,x):
        return (p+r['offset']+r['slope']*(S-f-x)
                -r['rush']*np.maximum(Q-S+r['shift'],0.))

    def reach(x):
        # Below s-f the minimum gradient weakly decreases. Above s-f
        # the zero-stock choice itself is feasible in the physical closure.
        Q=np.minimum(h,C+.5*x)
        S=np.maximum(s,f+x)
        return (s-f-x<=r['itol'])|(gap(r['plo'],Q,S,x)<=r['gtol'])

    upper=reach(right)
    lo=left.copy()
    hi=np.where(reach(left),left,right)
    for _ in range(60):
        mid=.5*(lo+hi)
        enough=reach(mid)
        hi=np.where(enough,mid,hi)
        lo=np.where(enough,lo,mid)
    # If the highest stock t is attainable then q_min cannot fall with x.
    # Otherwise max S=q*+cap and q_min=q*: the rush argument is constant.
    # Both imply a nonincreasing maximum gradient at later x.
    stock=np.minimum(t,np.minimum(h,C+.5*hi)+c)
    output=np.maximum.reduce([q,b+hi,stock-c])
    lower=gap(r['phi'],output,stock,hi)>=-r['gtol']
    feasible=domain&upper&lower
    return dict(feasible=feasible,minimum=np.where(feasible,hi,0.),
                physical=~domain,too_high=domain&~upper,too_low=domain&upper&~lower)
