"""#688. Population standard deviation over a box of monthly intervals."""
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _integers(lo, hi):
    """Put all binary endpoints on one exact grid before subtracting levels."""
    a, b = np.asarray(lo), np.asarray(hi)
    require(a.ndim == 1 and a.shape == b.shape and 2 <= len(a) <= 22
            and all(x.dtype.kind in 'fiu' and np.isfinite(x).all() for x in (a, b)),
            'Two to twenty-two paired finite real observations')
    ratios = [v.as_integer_ratio() for v in a.tolist()+b.tolist()]
    # Integer and floating-point denominators are powers of two.
    unit = max(d for _, d in ratios)
    grid = [int(v)*(unit//d) for v, d in ratios]
    lower, upper = grid[:len(a)], grid[len(a):]
    require(all(l <= h for l, h in zip(lower, upper, strict=True)), 'Ordered interval endpoints')
    return lower, upper, unit


def _variance_numerator(values):
    """Integer sum of squared deviations multiplied by n**2."""
    n, total = len(values), sum(values)
    return sum((n*x-total)**2 for x in values)


def _sd(values, unit):
    # Form the variance only after centering. Decimal keeps the square
    # representable even when the original SD is near float range limits.
    with localcontext() as ctx:
        ctx.prec = 48
        variance = Decimal(_variance_numerator(values))/Decimal(len(values)**3*unit**2)
        return float(variance.sqrt())


def _minimum(lo, hi, unit):
    """Minimize over a common center, clipping each observation to its box."""
    if max(lo) <= min(hi):
        return 0.
    edges = sorted(set(lo+hi))
    for left, right in zip(edges, edges[1:]):
        # Within this segment the stationary center is the mean of the
        # endpoints outside it. Intervals containing the center contribute zero.
        fixed = [v for v in lo if v >= right]+[v for v in hi if v <= left]
        count, total = len(fixed), sum(fixed)
        if count and count*left <= total <= count*right:
            witness = [min(max(total, count*l), count*h) for l, h in zip(lo, hi, strict=True)]
            require(sum(witness) == len(lo)*total, 'Clipped center equals the witness mean')
            return _sd(witness, unit*count)
    raise ArithmeticError('Missing stationary interval for the convex minimum')


def _half(lo, hi):
    """All vertices of at most eleven coordinates, with centered sums."""
    k = len(lo)
    bits = np.arange(1 << k, dtype=np.uint16)[:, None] & (1 << np.arange(k, dtype=np.uint16))
    values = np.where(bits, hi, lo)
    mean = values.mean(axis=1)
    values -= mean[:, None]
    return mean, np.einsum('ij,ij->i', values, values)


def _maximum(lo, hi, unit):
    """Combine every pair of half-box vertices by the within/between identity."""
    n = len(lo)
    origin, span = min(lo), max(hi)-min(lo)
    if span == 0:
        return 0.
    a, b = (np.array([(v-origin)/span for v in x]) for x in (lo, hi))
    k = n//2
    lm, ls = _half(a[:k], b[:k])
    rm, rs = _half(a[k:], b[k:])
    # At n=22 the shared workspace contains 256 x 2048 doubles (4 MiB).
    block = np.empty((min(256, len(lm)), len(rm)))
    best = -1.
    for start in range(0, len(lm), len(block)):
        stop = min(start+len(block), len(lm))
        scores = block[:stop-start]
        np.subtract(lm[start:stop, None], rm[None, :], out=scores)
        np.square(scores, out=scores)
        scores *= k*(n-k)/n
        scores += ls[start:stop, None]
        scores += rs[None, :]
        i, j = divmod(int(scores.argmax()), len(rm))
        if scores[i, j] > best:
            best = float(scores[i, j])
            address = (start+i) | (j << k)
    # Rebuild the winning point from its original endpoints and independently
    # check the centered score on the exact grid, without floating cancellation.
    witness = [hi[i] if address & (1 << i) else lo[i] for i in range(n)]
    direct = _variance_numerator(witness)/(n*span)**2
    require(abs(direct-best) <= 32*n*np.finfo(float).eps, 'Vertex and block scores agree')
    return _sd(witness, unit)


def bounds(lo, hi):
    """Return (minimum SD, maximum SD) with population divisor n.

    The box permits independent choices for each date. With shared underlying
    levels the returned interval is an outer bound. Variance is convex, so
    a maximum occurs at a vertex. Both values use their attaining witnesses.
    """
    lower, upper, unit = _integers(lo, hi)
    low = _minimum(lower, upper, unit)
    high = _maximum(lower, upper, unit)
    require(0. <= low <= high and np.isfinite(high), 'Ordered finite standard deviations')
    return low, high
