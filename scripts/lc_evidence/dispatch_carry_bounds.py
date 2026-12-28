"""#676. Analytic feasibility and gradient distance for the closed carry test."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
FIELDS = ('qlo', 'qhi', 'slo', 'shi', 'plo', 'phi', 'floor', 'cap',
          'offset', 'slope', 'rush', 'shift', 'gtol', 'itol')


def bounds(rows):
    """Return masks ``base``, ``ok``, ``high``, ``low`` and the gradient distance.

    The three coordinate intervals and the stock and quantity constraints
    define a closed feasible set. ``distance`` is the minimum absolute
    additive change to g that would satisfy the gradient and inventory
    conditions on that set. Empty sets carry distance zero and no KKT flag.
    """
    require(isinstance(rows, Mapping) and set(FIELDS) <= rows.keys(), 'Complete carry bound inputs')
    arrays = [np.asarray(rows[name]) for name in FIELDS]
    shape = arrays[0].shape
    require(len(shape) == 1 and all(x.shape == shape and x.dtype.kind in 'fiu' for x in arrays),
            'One aligned real vector per bound or coefficient')
    with np.errstate(over='ignore', invalid='ignore'):
        arrays = [x.astype(float, copy=False) for x in arrays]
    require(all(np.isfinite(x).all() for x in arrays), 'Finite carry inputs')
    qlo, qhi, slo, shi, plo, phi, floor, cap, offset, slope, rush, shift, gtol, itol = arrays
    require((slope > 0.).all() and (rush >= 0.).all() and (gtol >= 0.).all() and (itol >= 0.).all(),
            'Positive carry slope and nonnegative rush and tolerances')

    stock_lo = np.maximum(slo, floor)
    with np.errstate(over='ignore'):
        stock_hi = np.minimum(shi, qhi + cap)
        cap_ok = stock_lo - qhi <= cap
    base = (qlo <= qhi) & (plo <= phi) & (stock_lo <= stock_hi) & cap_ok
    distance = np.zeros(shape)
    low, high, ok = (np.zeros(shape, dtype=bool) for _ in range(3))
    if not base.any():
        return dict(base=base, ok=ok, high=high, low=low, distance=distance)

    qlo, qhi, plo, phi, floor, cap, offset, slope, rush, shift, gtol, itol = (
        x[base] for x in (qlo, qhi, plo, phi, floor, cap, offset, slope, rush, shift, gtol, itol))
    stock_lo, stock_hi = stock_lo[base], stock_hi[base]

    def gradient(q, s, p):
        return p + offset + slope * (s - floor) - rush * np.maximum(q - s + shift, 0.)

    with np.errstate(over='ignore', invalid='ignore'):
        near_hi = np.minimum(stock_hi, floor + itol)
        near = (stock_lo <= near_hi) & (stock_lo - floor <= itol)
        # The smallest q permitted at fixed s is max(qlo, s-cap). As s
        # increases, that q increases by at most the increase in s, so the
        # upper gradient remains increasing even when the cap is active.
        maxima_stock = np.stack((stock_hi, np.maximum(stock_lo, near_hi)))
        maxima_q = np.clip(maxima_stock - cap, qlo, qhi)
        gmax, gnear = gradient(maxima_q, maxima_stock, phi)
        gmin = gradient(qhi, stock_lo, plo)
    require(np.isfinite([gmin, gmax, gnear]).all(), 'Finite gradient extrema')

    # A continuous gradient on the convex feasible domain attains every
    # value between its extrema. The near-stock branch needs only g >= -gtol.
    below = gmax < -gtol
    above = (gmin > gtol) & ~near
    success = ((gmin <= gtol) & ~below) | (near & (gnear >= -gtol))
    require(np.all(below.astype(int) + above + success == 1), 'Exhaustive carry classification')
    low[base], high[base], ok[base] = below, above, success
    gap = np.zeros_like(gmin)
    gap[below] = -gtol[below] - gmax[below]
    gap[above] = gmin[above] - gtol[above]
    distance[base] = gap
    return dict(base=base, ok=ok, high=high, low=low, distance=distance)
