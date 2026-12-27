"""#643. Bound cross-date price–output covariance under retrospective sign selection."""
from itertools import product
from math import fsum
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT / 'references/lc_evidence_dispatch_demand_clock_20261228.json'
FILES = [REG, Path(__file__).resolve()]
EPS = read(REG)['threshold']
N = 22


def _rectangle_bound(vertices):
    """Enclose each pair product separately; the extremes need not be joint witnesses."""
    low = vertices[:, :, :2].min(axis=1)
    high = vertices[:, :, :2].max(axis=1)
    i, j = np.triu_indices(N, k=1)
    a, b = low[i] - high[j], high[i] - low[j]
    corners = np.stack([p[:, 0]*q[:, 1] for p, q in product((a, b), repeat=2)])
    # Population covariance is the sum of all unordered difference products / N**2.
    return fsum(corners.min(axis=0))/N**2, fsum(corners.max(axis=0))/N**2


def _covariance(cells):
    pq = cells[:, :2]
    centered = pq - pq.mean(axis=0)
    return fsum(centered[:, 0]*centered[:, 1])/N


def _summary(vertices, witnesses):
    lower, upper = _rectangle_bound(vertices)
    return dict(lower=lower, upper=upper, witness=[_covariance(w) for w in witnesses],
                build_possible=int(np.count_nonzero(vertices[:, :, 2].max(axis=1) > EPS)))


def check(cells, spot):
    """Return only full-window bounds, witness covariances, and stock-build counts.

    Witness orientations are aligned then reversed, with opening as the outer
    index for their joint Cartesian product. A zero observed direction uses
    equal weights. The rectangle bound can be wider than the true hull range.
    """
    table, observed = np.asarray(cells), np.asarray(spot)
    require(table.shape == (N, 2, 2, 4) and observed.shape == (N,)
            and all(a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in (table, observed)),
            'Complete real 22-month sign cells and observed spot changes')
    table = table.astype(np.float64, copy=False)
    direction = np.where(observed > EPS, 1., np.where(observed < -EPS, -1., 0.))
    aligned = .5*(1. + direction[:, None]*np.array([-1., 1.]))
    weights = (aligned, aligned[:, ::-1])
    with np.errstate(over='raise', invalid='raise'):
        opening, target = table.mean(axis=2), table.mean(axis=1)
        single = lambda v: [np.einsum('ni,nik->nk', w, v) for w in weights]
        joint = [np.einsum('ni,nj,nijk->nk', w, u, table) for w, u in product(weights, repeat=2)]
        return dict(opening=_summary(opening, single(opening)), target=_summary(target, single(target)),
                    joint=_summary(table.reshape(N, 4, 4), joint))
