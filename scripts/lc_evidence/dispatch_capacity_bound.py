"""#662. Supremum of extra self-operated production under fixed dispatch.

Each row is one current history. Its extra tonnage by route must be chosen
before the next innovation. Deliveries, toll production, active lines and
input arrivals remain fixed. Only one subsequent period is protected.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
ROOM_TOL = 1.e-10


def _levels(value, *, unbounded=False):
    a = np.asarray(value)
    require(a.dtype.kind in 'fiu', 'Real quantity levels required')
    a = a.astype(float, copy=False)
    require((np.isfinite(a) | (unbounded & np.isposinf(a))).all(),
            'Only a production ceiling may be positive infinity')
    return a


def bounds(room, ore, future):
    """Compute three per-history suprema, all in original product units.

    room is unused own capacity in spodumene, mica and brine order.
    ore and future are original closing balances of the first two routes,
    already converted as (1 + raw_end) * feed0. They must remain strictly
    positive. Brine has no such account in this model. Only capacity can
    have a small numerical undershoot, which is flagged before setting it
    to zero. The slot-only supremum is always attained.
    """
    room, ore, future = map(_levels, (room, ore, future))
    require(room.ndim == 2 and room.shape[1] == 3 and len(room) > 0,
            'Three self-operated routes per current history')
    n = len(room)
    require(ore.shape == (n, 2) and future.shape == (n, 16, 2),
            'Two ore accounts and all sixteen successors per history')
    require(room.min() >= -ROOM_TOL and min(ore.min(), future.min()) > 0.,
            'Valid own capacity and strictly positive original ore balances')
    numerical = (room < 0.).any(axis=1)
    slots = np.maximum(room, 0.)
    slot = slots.sum(axis=1)

    def restricted(available):
        # Each extra unit reduces this route's closing balance at BOTH
        # dates by one. Equality with the ore bound is excluded even on a tie.
        route = np.minimum(slots[:, :2], available)
        return route.sum(axis=1)+slots[:, 2], (slots[:, :2] < available).all(axis=1)

    now, now_closed = restricted(ore)
    safe, safe_closed = restricted(np.minimum(ore, future.min(axis=1)))
    require(np.isfinite(slot).all() and (safe <= now).all() and (now <= slot).all()
            and (safe_closed <= now_closed).all(), 'Nested production suprema')
    return dict(slot=slot, now=now, safe=safe, now_closed=now_closed,
                safe_closed=safe_closed, numerical=numerical)


def classify(bound, closed, D, eps):
    """Test a signed required increment and a closed absolute error band.

    U = bound. The feasible interval starts at zero and ends at U, including
    U only for closed rows with finite U. Positive infinity denotes no cap,
    ignoring the endpoint flag. exact, below, above and edge partition targets:
    D feasible, D < 0, D > U, or D = U at an open endpoint, respectively.
    within includes exact and tests intersection with [D-eps, D+eps].
    band_below, band_above and band_edge classify misses of that band.
    band_edge means its lower end just touches the excluded upper endpoint.
    All comparisons use the supplied units and no extra comparison tolerance.
    """
    upper = _levels(bound, unbounded=True)
    require(upper.ndim == 1 and len(upper) > 0 and upper.min() >= 0.,
            'One nonnegative supremum per history')

    def align(a):
        require(a.shape in ((), upper.shape), 'Scalar or one entry per history')
        return np.broadcast_to(a, upper.shape)

    closed = align(np.asarray(closed))
    require(closed.dtype.kind == 'b' and ((upper > 0.) | closed).all(),
            'Boolean endpoint flags and nonempty attainable intervals')
    target, width = align(_levels(D)), align(_levels(eps))
    require(width.min() >= 0., 'Nonnegative absolute half-width')
    below = target < 0.
    above = target > upper
    edge = (target == upper) & ~closed
    exact = ~(below | above | edge)

    # Compare D with U + eps without losing a tiny band at an open endpoint.
    # Subtract the larger term so that the difference near equality is exact.
    gap = np.maximum(target, 0.) - np.maximum(upper, width)
    other = np.minimum(upper, width)
    band_below = target < -width
    band_above = gap > other
    band_edge = (gap == other) & ~closed
    within = ~(band_below | band_above | band_edge)
    return dict(exact=exact, within=within, below=below, above=above, edge=edge,
                band_below=band_below, band_above=band_above, band_edge=band_edge)
