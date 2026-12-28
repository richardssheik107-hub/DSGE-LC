"""#684. Covariance moments under independent equal-weight monthly draws."""

from itertools import combinations
from math import fsum, ldexp, sqrt
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _mean(x):
    return fsum(x) / len(x)


def _rms(x):
    scale = float(np.abs(x).max())
    return scale * sqrt(_mean(np.square(x / scale))) if scale else 0.


def _factor(x, y):
    """Express X and Y along one unit-variance coordinate and an orthogonal residual."""
    scale = float(np.abs(x).max())
    if not scale:
        return 0., 0., _rms(y)
    unit = x / scale
    rms = sqrt(_mean(np.square(unit)))
    unit /= rms
    slope = _mean(unit * y)
    return scale * rms, slope, _rms(y - slope * unit)


def exact(pairs):
    """Return mean and variance of the sample covariance with denominator n.

    Draw one original price and output pair uniformly within every month,
    independently across months. The sample means in the covariance are
    random. This is an independent-month reference distribution.
    """
    n = len(pairs)
    require(n >= 2, 'At least two monthly distributions')
    blocks = [np.asarray(rows) for rows in pairs]
    require(all(b.ndim == 2 and b.shape[1] == 2 and len(b) > 0 and b.dtype.kind in 'fiu'
                and np.isfinite(b).all() for b in blocks), 'Finite nonempty price-output pairs every month')
    with np.errstate(over='ignore', under='ignore'):
        blocks = [b.astype(float, copy=False) for b in blocks]
    require(all(np.isfinite(b).all() for b in blocks), 'Monthly price-output pairs representable as floats')

    # Use exact binary power rescaling before translation. Local centering
    # also keeps small within-month variations when monthly means are distant.
    powers = np.frexp(np.maximum.reduce([np.abs(b).max(axis=0) for b in blocks]))[1]
    anchor = np.ldexp(blocks[0][0], -powers)
    means, deviations = [], []
    with np.errstate(under='ignore'):
        for rows in blocks:
            scaled = np.ldexp(rows, -powers)
            shifted = scaled - scaled[0]
            local_mean = np.asarray([_mean(shifted[:, j]) for j in range(2)])
            deviations.append(shifted - local_mean)
            means.append((scaled[0] - anchor) + local_mean)
        offsets = np.asarray(means)
        offsets -= [_mean(offsets[:, j]) for j in range(2)]

        cross = (n - 1.) / n
        within = fsum(_mean(row[:, 0] * row[:, 1]) for row in deviations)
        mean = (fsum(offsets[:, 0] * offsets[:, 1]) + cross * within) / n
        variances, factors = [], []
        for (a, b), (x, y) in zip(offsets, (row.T for row in deviations), strict=True):
            score = b * x + a * y + cross * (x * y)
            variances.append(_mean(np.square(score - _mean(score))))
            factors.append(_factor(x, y))

        # For i != j, the covariance contribution is proportional to
        # X_i Y_j + X_j Y_i. Its variance is a sum of squares after projection,
        # even when the two within-month covariances have opposite signs.
        pair = fsum(fsum((sx * cy, sy * cx))**2 + (sx * ry)**2 + (sy * rx)**2
                    for (sx, cx, rx), (sy, cy, ry) in combinations(factors, 2))
        variance = fsum(variances) / n**2 + pair / n**4

    power = int(powers.sum())
    try:
        return dict(mean=ldexp(mean, power), variance=ldexp(variance, 2 * power))
    except OverflowError as exc:
        raise ValueError('Covariance moments exceed floating-point range') from exc
