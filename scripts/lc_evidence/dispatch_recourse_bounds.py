"""#701. Two dated own-feed losses with capped customer toll recourse."""
from fractions import Fraction
from math import inf, nextafter
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _flows(values, shape):
    a = np.asarray(values)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all()
            and (a >= 0.).all(), 'Aligned finite nonnegative flows at two dates')
    return a


def _outward(value, direction):
    try:
        rounded = float(value)
    except OverflowError as error:
        raise ValueError('Recourse quantity exceeds float range') from error
    if (Fraction(rounded)-value)*direction < 0:
        return nextafter(rounded, direction*inf)
    return rounded


def _exact(value):
    if isinstance(value, np.floating):
        return Fraction(*value.as_integer_ratio())
    return Fraction(value)


def _one(o, arrivals, use, conversion):
    o = _exact(o)
    a1, a2 = map(_exact, arrivals)
    u1, u2 = map(_exact, use)
    c1, c2 = map(_exact, conversion)
    a, u = a1+a2, u1+u2
    require(o+a1-u1 > 0 and o+a-u > 0, 'Original own-feed stocks must stay strictly positive')

    # Switching own production to tolling spares own feed. It cannot
    # create own feed by converting more than the original own production.
    free1 = o-u1+min(u1, c1)
    free2 = free1-u2+min(u2, c2)
    first = min(1, 1+free1/a1) if a1 else 1
    both = min(first, 1+free2/a) if a else first
    need_first, need_both = max(0, u1-o), max(0, u-o)
    return (_outward(first, 1), _outward(both, 1), free1 > 0, min(free1, free2) > 0,
            _outward(need_first, -1), _outward(need_both, -1))


def envelope(opening, arrivals, use, conversion):
    """Return tolerable common receipt losses and recourse at a total loss.

    All quantities share one physical input-equivalent scale. Loss applies
    to each date's own arrivals, preserving the original opening inventory.
    Supremum fractions and minimum required tons do not assert attainment
    at zero stock; the full-loss flags apply the strict test separately.
    """
    stock = np.asarray(opening)
    require(stock.ndim == 1 and len(stock) > 0 and stock.dtype.kind in 'fiu'
            and np.isfinite(stock).all() and (stock > 0.).all(),
            'Positive finite opening own stock per history')
    flows = [_flows(values, (len(stock), 2)) for values in (arrivals, use, conversion)]
    results = [_one(*values) for values in zip(stock.tolist(), *(a.tolist() for a in flows), strict=True)]
    keys = ('first', 'both', 'pass_first', 'pass_both', 'need_first', 'need_both')
    return {key: np.array(column) for key, column in zip(keys, zip(*results, strict=True), strict=True)}
