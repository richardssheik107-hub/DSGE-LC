"""#641. Match two signed five-step trees by their original innovations."""
from pathlib import Path

import numpy as np

from . import delivery_book as book, delivery_lag as lag, live_timed_verify as timed
from .record import require


FILES = list(dict.fromkeys([*book.FILES, *lag.FILES, *timed.FILES, Path(__file__).resolve()]))
H = 5
STATE = book.K['state']


def _layout(x):
    require(len(x) == H + 1, 'Exactly five transitions and their terminal states')
    for j, rows in enumerate(x):
        require(isinstance(rows, np.ndarray) and rows.shape == (8**j, 27)
                and rows.dtype.kind in 'fiu' and np.isfinite(rows).all(), 'Complete finite signed states')


def _openings(m, k, x0, x1, rho, scales):
    roots = np.stack([x0[0][0], x1[0][0]])
    signs = m.eps[[2*k + 1, 2*(k + 4) + 1]]
    errors = dict(
        common=timed.peak(roots[1, 1:] - roots[0, 1:]),
        demand=timed.peak((roots[:, 0] - roots[:, 23]) / m.now - signs[:, 0]*m.primitive[0]),
        investment=timed.peak(roots[:, 2] - signs[:, 2]*scales[2]),
        collateral=timed.peak(roots[:, 3] - signs[:, 3]*scales[3]),
        queued=timed.peak(roots[:, 24]),
    )
    # #571 puts an inherited material shift in state 1 without a separate
    # coordinate. Its one-lag bound is strictly smaller than the innovation.
    material_lag = roots[:, 1] - signs[:, 1]*scales[1]
    demand_bound = (rho[0]*m.now + m.later)*m.primitive[0]
    require(max(errors.values()) <= STATE
            and np.all(np.abs(material_lag) <= rho[1]*scales[1] + STATE)
            and np.all(np.abs(roots[:, 23]) <= demand_bound + STATE),
            'Starting pair must have the same inherited state and the registered root innovations')
    return errors


def _innovations(m, rho, signs, parent, child):
    _, pre, queued = timed.signal(parent, rho[0], (m.now, m.later, m.end), m.primitive[0], signs[:, 0])
    y = child.reshape(len(parent), 8, 27)
    actual = np.empty((*y.shape[:2], 4))
    actual[:, :, 0] = (y[:, :, 0] - pre[:, None]) / m.now
    actual[:, :, 1:] = y[:, :, 1:4] - parent[:, None, 1:4]*rho[1:]
    queue_error = timed.peak(y[:, :, 23] - pre[:, None], y[:, :, 24] - queued[:, None])
    return actual, queue_error


def verify(t, k, x0, x1):
    """Check pair k versus k+4, on the retained positive-collateral kernel.

    The caller authenticates the source receipts and their common vintage and arm.
    Only the initial demand innovation differs. Inherited demand evolves
    separately in the two trees, so subsequent state levels can differ.
    """
    require(isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)) and 0 <= k < 4,
            'One of four original demand pairs')
    require((t.ix, t.mode, t.ns) == (1, 'near', 27) and not t.extra, 'Registered i1_near state tree')
    _layout(x0)
    _layout(x1)
    timed.center(t)  # Authenticate the model's order, timing weights and original probabilities.
    m = t.m
    rho, scales = map(np.asarray, (m.p.shock_persistence, m.p.shock_scales))
    require(rho.shape == scales.shape == (4,) and np.isfinite([rho, scales]).all()
            and np.all(scales > 0.) and 0. <= rho[1] < 1.
            and tuple(m.p.shock_names) == ('z_omega', 'z_m', 'z_pj', 'z_kappa'), 'Original shock units')
    initial = _openings(m, k, x0, x1, rho, scales)
    signs = m.eps[1::2]
    expected = signs*np.r_[m.primitive[0], scales[1:]]
    innovation = paired = queue = 0.
    branches = 0
    for j in range(H):
        for lo in range(0, len(x0[j]), 512):
            hi = min(lo + 512, len(x0[j]))
            here, later = slice(lo, hi), slice(8*lo, 8*hi)
            a, qa = _innovations(m, rho, signs, x0[j][here], x0[j+1][later])
            b, qb = _innovations(m, rho, signs, x1[j][here], x1[j+1][later])
            innovation = max(innovation, timed.peak(a - expected, b - expected))
            paired = max(paired, timed.peak(a - b))
            queue = max(queue, qa, qb)
            require(max(innovation, paired, queue) <= STATE,
                    f'Original ordered innovations and demand queue at layer {j+1}')
            branches += 8*(hi-lo)
    return dict(branches=branches, initial=initial, innovation=innovation, paired=paired, queue=queue)
