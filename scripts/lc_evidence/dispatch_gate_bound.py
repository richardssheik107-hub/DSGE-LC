"""Necessary dispatch changes from the same-branch production and stock bands."""

from pathlib import Path

import numpy as np

from . import dispatch_capacity_joint as bands
from .record import require


FILES = [*bands.FILES, Path(__file__).resolve()]
SURVIVAL = .99


def intervals(b, g, truth):
    """Return the attainable interval of ``G_new - g`` within the accounting test.

    ``b`` and ``g`` are preceding plant stock and original dispatch, both in
    units of the branch's preceding output. The Q and S entries of ``truth``
    are observed log changes. Their sign and proximity bands are the same as
    in #662. Here production and plant stock may each move either way within
    its band, without any route, order or price optimization. Dispatch can be
    zero. ``fixed`` marks feasible branches where dispatch can stay at ``g``.

    The endpoint arrays stay aligned with the input, including empty rows.
    Use ``feasible`` to distinguish an empty interval from a feasible point.
    """
    raw = np.asarray(b)
    require(raw.ndim == 1 and len(raw) > 0, 'One opening stock ratio per branch')
    b = bands._finite(raw, raw.shape, 'Finite opening stock ratios')
    g = bands._finite(g, raw.shape, 'One original dispatch ratio per branch')
    target = bands._finite(truth, (4,), 'One finite P, Q, stock and basis observation')
    require((b > 0.).all() and (g > 0.).all(), 'Positive opening stock and original dispatch')

    loglo, loghi, left, right = bands._log_band(target[[1, 2]])
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        qlo, slo = np.exp(loglo)
        qhi, shi = np.exp(loghi)
        # The stock balance is increasing in production and decreasing in
        # ending stock. Both coordinates must attain the corresponding corner
        # for a dispatch endpoint to be closed.
        gate_lo = qlo + b * (SURVIVAL - shi)
        gate_hi = qhi + b * (SURVIVAL - slo)
    require(0. < qlo <= qhi < np.inf and 0. < slo <= shi < np.inf and
            np.isfinite(gate_lo).all() and np.isfinite(gate_hi).all(), 'Finite, positive band levels and finite dispatch endpoints')

    lower_closed = (gate_lo < 0.) | (left[0] & right[1])
    upper_closed = np.full(raw.shape, right[0] & left[1], dtype=bool)
    clipped = np.maximum(gate_lo, 0.)
    feasible = (clipped < gate_hi) | ((clipped == gate_hi) & lower_closed & upper_closed)
    # Compare in dispatch levels so shifting by a large original dispatch
    # cannot turn a narrow interval into a false zero-width classification.
    above_lo = (g > clipped) | ((g == clipped) & lower_closed)
    below_hi = (g < gate_hi) | ((g == gate_hi) & upper_closed)
    with np.errstate(over='ignore'):
        lo, hi = clipped - g, gate_hi - g
    require(np.isfinite(lo).all() and np.isfinite(hi).all(), 'Finite dispatch-change endpoints')
    return dict(lo=lo, hi=hi, lower_closed=lower_closed, upper_closed=upper_closed,
                feasible=feasible, fixed=feasible & above_lo & below_hi)
