"""#707. Minimum conversion into toll production on three process lines."""
from fractions import Fraction
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve(), Path(__file__).with_name('record.py').resolve()]


def _exact(values, shape, name):
    a = np.asarray(values)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all()
            and (a >= 0.).all(), 'Finite nonnegative ' + name)
    if a.dtype.kind == 'f':
        values = [Fraction(*v.as_integer_ratio()) for v in a.flat]
    else:
        values = [Fraction(int(v)) for v in a.flat]
    return values[0] if shape == () else np.array(values, dtype=object)


def project(lo, hi, t, u, r, c, w, B):
    """Return (output by line, minimum-conversion witness) or None.

    The three line limits and the shared contract are closed constraints.
    Conversion displaces own production with separately supplied customer
    feed. It does not increase the available own feed on any line.
    """
    lo = _exact(lo, (3,), 'lower output')
    hi = _exact(hi, (3,), 'upper output')
    t = _exact(t, (3,), 'fixed toll production')
    u = _exact(u, (3,), 'own line capacity')
    r = _exact(r, (3,), 'own feed capacity')
    c = _exact(c, (), 'shared conversion cap')
    w = _exact(w, (3,), 'line conversion caps')
    B = _exact(B, (), 'contract production floor')
    if (lo > hi).any():
        return None

    own = np.minimum(u, r)
    x = np.maximum(0, lo-t-own)
    xmax = np.minimum(w, hi-t)
    if (x > xmax).any():
        return None

    q = np.minimum(hi, t+x+own)
    # Once q reaches its upper bound, increasing conversion can no longer
    # help the total contract. Before then the gain is one-for-one.
    gain = np.minimum(xmax-x, hi-q)
    extra = max(0, B-sum(q))
    if extra > sum(gain) or sum(x)+extra > c:
        return None

    for i, room in enumerate(gain):
        change = min(extra, room)
        x[i] += change
        q[i] += change
        extra -= change

    require((lo <= q).all() and (q <= hi).all() and (t+x <= q).all()
            and (q <= t+x+own).all() and (x >= 0).all() and (x <= w).all()
            and sum(x) <= c and sum(q) >= B, 'Invalid native projection witness')
    return q.astype(float), x.astype(float)
