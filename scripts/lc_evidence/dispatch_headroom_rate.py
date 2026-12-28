"""#709. Minimum shared fraction of inactive capacity on three lines."""
from fractions import Fraction
from itertools import product
from math import nextafter
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve(), Path(__file__).with_name('record.py').resolve()]


def _exact(values, shape, name):
    a = np.asarray(values)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all()
            and (a >= 0).all(), 'Finite nonnegative ' + name)
    if a.dtype.kind == 'f':
        values = tuple(Fraction(*v.as_integer_ratio()) for v in a.flat)
    else:
        values = tuple(Fraction(int(v)) for v in a.flat)
    return values[0] if shape == () else values


def rate(lo, hi, base, spare, B):
    """Return the least feasible common increment in [0, 1], or None.

    Each line may use at most its ore bound and its enabled capacity.
    All physical comparisons use the exact values of the input numbers.
    The returned float rounds upward when the exact minimum is between floats.
    """
    lo = _exact(lo, (3,), 'lower output')
    hi = _exact(hi, (3,), 'upper output')
    base = _exact(base, (3,), 'current line capacity')
    spare = _exact(spare, (3,), 'additional line capacity')
    B = _exact(B, (), 'total output floor')

    full = tuple(min(h, b+s) for h, b, s in zip(hi, base, spare, strict=True))
    if any(q < l for q, l in zip(full, lo, strict=True)) or sum(full) < B:
        return None

    least = max(((l-b)/s for l, b, s in zip(lo, base, spare, strict=True) if l > b),
                default=Fraction(0))
    # A sum of linewise minima is the minimum over these eight affine
    # sums. Every sum must support the aggregate floor at the same rate.
    for slot in product((False, True), repeat=3):
        intercept = sum(b if s else h for s, b, h in zip(slot, base, hi, strict=True))
        if B > intercept:
            slope = sum(v for s, v in zip(slot, spare, strict=True) if s)
            least = max(least, (B-intercept)/slope)

    value = float(least)
    return nextafter(value, 1.) if Fraction(value) < least else value
