"""#702. A common first decision and branch-specific toll recourse."""
from fractions import Fraction
from itertools import product
from math import nextafter
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve(), Path(__file__).with_name('record.py').resolve()]


def _exact(value, shape, name):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all()
            and (a >= 0).all(), 'Finite nonnegative ' + name)
    exact = np.empty(shape, dtype=object)
    for i in np.ndindex(shape):
        v = a[i]
        exact[i] = Fraction(*v.as_integer_ratio()) if a.dtype.kind == 'f' else Fraction(int(v))
    return exact.item() if shape == () else exact


def _upper(lines):
    """Solve every slope * f <= allowance for 0 <= f <= 1."""
    return min((allowance/slope for slope, allowance in lines if slope > allowance),
               default=Fraction(1))


def cut(a, b, u, c, y, d, w, h):
    """Return (fraction, common first conversion, eight second conversions).

    Inputs share a physical quantity unit. The two consumption routes have
    separate inventories and share a conversion contract at each node.
    Stock constraints use the closure, so stock can be zero at this upper
    bound. The fraction rounds down and witness quantities round to nearest
    when converted from the exact physical calculation to floats.
    """
    a = _exact(a, (2,), 'first receipts')
    b = _exact(b, (2,), 'first stocks')
    u = _exact(u, (2,), 'first route capacities')
    c = _exact(c, (), 'first shared contract')
    y = _exact(y, (8, 2), 'cumulative receipts')
    d = _exact(d, (8, 2), 'minimum subsequent stocks')
    w = _exact(w, (8, 2), 'second route capacities')
    h = _exact(h, (8,), 'second shared contracts')
    require((b > 0).all() and (d > 0).all(), 'Positive original ore stocks')
    require((y >= a).all(), 'Cumulative receipts must include first receipts')

    # l_i is the maximum of these affine lines, including zero. The sum
    # of two maxima uses every pairing, including across distinct branches.
    lines = [[(0, 0), (a[i], b[i]),
              *((y[k, i], d[k, i]+min(w[k, i], h[k])) for k in range(8))]
             for i in range(2)]
    per_route = [_upper((s, t+u[i]) for s, t in li) for i, li in enumerate(lines)]
    both_routes = _upper((s+r, t+q+c) for (s, t), (r, q) in product(*lines))
    joint = min(c, sum(u))
    branch_total = _upper((sum(yk), sum(dk)+hk+joint) for yk, dk, hk in zip(y, d, h))
    limit = min(*per_route, both_routes, branch_total)
    fraction = float(limit)
    if Fraction(fraction) > limit:
        fraction = nextafter(fraction, 0.)
    f = Fraction(fraction)

    need = f*y-d
    first = np.array([max(f*s-t for s, t in li) for li in lines], dtype=object)
    minimum = max(0, *(sum(row)-hk for row, hk in zip(need, h)))
    extra = max(0, minimum-sum(first))
    left = min(extra, u[0]-first[0])
    first += [left, extra-left]
    second = np.maximum(need-first, 0)

    require((first >= 0).all() and (first <= u).all() and sum(first) <= c
            and (second >= 0).all() and (second <= w).all() and (second.sum(axis=1) <= h).all()
            and (b+first >= f*a).all() and (d+first+second >= f*y).all(),
            'Invalid conversion witness at the overlap cut')
    return fraction, first.astype(float), second.astype(float)
