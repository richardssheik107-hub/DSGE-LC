"""#662. Same-history bands for a fixed-dispatch production increase."""
from pathlib import Path

import numpy as np

from . import dispatch_joint_screen as prior
from .record import require


FILES = list(dict.fromkeys([*prior.FILES, Path(__file__).resolve()]))
FIELDS = ('Q','I','QI','PQI','PQIB')
EPS, BAND = prior.EPS, prior.BAND


def _finite(data, shape, message):
    array = np.asarray(data)
    require(array.shape == shape and array.dtype.kind in 'fiu' and np.isfinite(array).all(),message)
    return array.astype(np.float64,copy=False)


def _log_band(truth):
    """The tolerance band is closed, while a nonflat sign boundary is open."""
    lower = np.maximum(truth-BAND,np.where(truth>EPS,EPS,np.where(truth< -EPS,-np.inf,-EPS)))
    upper = np.minimum(truth+BAND,np.where(truth< -EPS,-EPS,np.where(truth>EPS,np.inf,EPS)))
    closed_low = (truth<=EPS) | (lower>EPS)
    closed_high = (truth>=-EPS) | (upper< -EPS)
    return lower,upper,closed_low,closed_high


def _increment(bound, base, existing):
    target = np.exp(bound)
    require(np.all(target>0.),'Positive level at the diagnostic boundary')
    delta = bound-base
    # Close values need the level difference before subtractive cancellation.
    return np.where(abs(delta)<=.5,existing*np.expm1(np.clip(delta,-.5,.5)),target-existing)


def _intersects(lower, upper, closed_low, closed_high):
    left,right = lower.max(axis=1),upper.min(axis=1)
    includes_left = (closed_low | (lower<left[:,None])).all(axis=1)
    includes_right = (closed_high | (upper>right[:,None])).all(axis=1)
    return (left<right) | ((left==right) & includes_left & includes_right)


def support(before, truth, old, ceiling, closed):
    """Return the five boolean bands per branch, in ``FIELDS`` order.

    ``old`` is previous plant stock divided by previous production.
    ``ceiling`` bounds additional tonnes in previous-production units.
    A finite upper endpoint is attainable exactly when ``closed`` is true.
    An infinite ceiling leaves the necessary diagnostic without a plant cap.
    Production and plant stocks add the same tonnes at fixed dispatch. The
    log price change and basis therefore enter only as fixed input gates.
    """
    b = np.asarray(before)
    require(b.ndim == 2 and b.shape[1:] == (4,) and len(b)>0,'Nonempty branch by four log quantities')
    n = len(b)
    b = _finite(b,(n,4),'Finite original branch quantities')
    target = _finite(truth,(4,),'One finite observed market vector')
    old = _finite(old,(n,),'One previous stock/output ratio per branch')
    cap,closed = map(np.asarray,(ceiling,closed))
    require((old>0.).all() and cap.shape == closed.shape == (n,) and cap.dtype.kind in 'fiu'
            and closed.dtype.kind == 'b' and (cap>=0.).all(), 'Positive opening stock and valid upper endpoints')
    cap = cap.astype(np.float64,copy=False)
    movable = [1,2]
    with np.errstate(over='raise',invalid='raise',under='ignore'):
        base = b[:,movable]
        existing = np.exp(base)
        require(np.all(existing>0.),'Positive production and plant stock ratios')
        scale = np.column_stack((np.ones(n),old))
        lo,hi,left,right = _log_band(target[movable])
        lo,hi = [np.column_stack((u,scale*_increment(e,base,existing)))
                 for e,u in ((lo,np.zeros(n)),(hi,cap))]
        left = np.column_stack((np.ones(n,dtype=bool),np.broadcast_to(left,(n,2))))
        right = np.column_stack((closed,np.broadcast_to(right,(n,2))))
        q,i,qi = [_intersects(lo[:,x],hi[:,x],left[:,x],right[:,x]) for x in ([0,1],[0,2],[0,1,2])]
        # At an unchanged branch use the exact published distance operation,
        # including binary rounding at the closed band. Zero is always feasible
        # except on an explicitly empty [0,0) set.
        ok=(prior.prior.directions(base)==prior.prior.directions(target[movable])) & (
            abs(base-target[movable])<=BAND)
        for values,zero,x in zip((q,i,qi),(ok[:,0],ok[:,1],ok.all(1)),([0,1],[0,2],[0,1,2]),strict=True):
            # When zero is the only possible increment, a rounded upper log
            # endpoint cannot overrule the original distance test at zero.
            only_zero = hi[:,x].min(axis=1)<=0.
            values[only_zero]=zero[only_zero] & ((cap>0.) | closed)[only_zero]
            values[~only_zero] |= zero[~only_zero]
        fixed = [0,3]
        sign = prior.prior.directions(b[:,fixed]) == prior.prior.directions(target[fixed])
        price,basis = (sign & (np.abs(b[:,fixed]-target[fixed])<=BAND)).T
    return np.column_stack((q,i,qi,qi & price,qi & price & basis))
