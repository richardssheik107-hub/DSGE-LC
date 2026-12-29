"""#817 V2. Frozen information cells for publication and realized production."""
from pathlib import Path

import numpy as np

from . import dispatch_plan_tilt as signed
from .record import ROOT, require


FILES = list(dict.fromkeys([*signed.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_v2_signal.py']))
EPS = 1.e-10
CELLS = (np.arange(1,256)[:,None] & (1 << np.arange(8))) != 0


def extract(t, X, V, j):
    """Read the native eight outcomes and their normalized producer-SDF weights."""
    require(j in (1,2), 'Original target or delayed target layer')
    q, _, w, _ = signed.model_rows(t,X,V,j,'A')
    return q,w


def _base_bounds(rlo, rhi, lo, hi):
    """Base values admitting one ratio in [rlo, rhi] and a level in [lo, hi]."""
    # The tolerance applies to the growth multiple (Q/Q_prev), not to the
    # published levels or to the intersection of the base intervals.
    bottom = rlo-EPS
    with np.errstate(over='ignore'):
        left = lo/(rhi+EPS)
        right = np.divide(hi,bottom,out=np.full_like(bottom,np.inf),where=bottom>0.)
    return left,right


def test_cells(q, w, hlo, hhi, ylo, yhi, blo, bhi):
    """Return five (parent, actual outcome) necessary-condition masks.

    q contains output multiples relative to each model parent's own Q_prev.
    w contains normalized SDF masses. For each case the observed values use
    one common, possibly unknown, survey base within [blo, bhi]. Search all
    nonempty cells containing the realization. An arbitrary conditional
    mixture can approach zero weight on the realization at a convex endpoint;
    the convex mask includes that endpoint as a conservative outer bound.
    No encoded choice of cell is treated as observable before production.
    """
    raw = tuple(np.asarray(x) for x in (q,w))
    levels = np.asarray((hlo,hhi,ylo,yhi,blo,bhi))
    require(all(np.isrealobj(x) for x in (*raw,levels)) and levels.shape==(6,),
            'Real sibling inputs and scalar level boundaries')
    q,w = (x.astype(float,copy=False) for x in raw)
    hlo,hhi,ylo,yhi,blo,bhi = levels.astype(float,copy=False)
    require(q.ndim==2 and q.shape==w.shape and q.shape[1]==8 and len(q)>0
            and all(np.isfinite(x).all() and (x>0.).all() for x in (q,w,levels)),
            'Positive finite levels and exactly eight siblings per parent')
    require(hlo<=hhi and ylo<=yhi and blo<=bhi and
            (abs(w.sum(axis=1)-1.)<=EPS).all(),
            'Ordered closed observation intervals and normalized producer weights')

    realized_left,realized_right = _base_bounds(q,q,ylo,yhi)
    realized_left = np.maximum(blo,realized_left)
    realized_right = np.minimum(bhi,realized_right)

    # Each cell has its own renormalization, using exactly the original masses.
    mass = w[:,None,:]*CELLS
    conditional_w = mass/mass.sum(axis=-1,keepdims=True)
    ratio = np.einsum('nks,ns->nk',conditional_w,q)
    left,right = _base_bounds(ratio,ratio,hlo,hhi)
    match = (np.maximum(realized_left[:,None,:],left[:,:,None])
             <= np.minimum(realized_right[:,None,:],right[:,:,None]))
    subsets = (match & CELLS).any(axis=1)
    # A singleton keeps the announced production equal to the realized branch.
    full = match[:,(1 << np.arange(8))-1,np.arange(8)]
    # Any positive-weight cell average lies in this interval. Endpoints remain
    # part of the test even if they exclude the proposed realized outcome.
    outer_left,outer_right = _base_bounds(q.min(axis=1),q.max(axis=1),hlo,hhi)
    convex = (np.maximum(realized_left,outer_left[:,None])
              <= np.minimum(realized_right,outer_right[:,None]))
    return dict(unconditional=match[:,-1,:],subsets=subsets,convex=convex,
                output=realized_left<=realized_right,full=full)

