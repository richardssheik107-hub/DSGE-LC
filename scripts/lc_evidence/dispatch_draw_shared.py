"""#684. Share innovation signs by calendar month across restarted trees.

The eight equally likely letters index the three retained primitive signs.
Sharing a letter does not reconcile inherited states or terminal decisions.
"""
from math import fsum
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _layout(pairs, endings):
    dates = np.asarray(endings)
    require(dates.ndim == 1 and dates.dtype.kind in 'iu' and len(dates) == len(pairs) > 0,
            'One integer calendar month per observation')
    dates = [int(d) for d in dates]
    require(all(a < b for a, b in zip(dates, dates[1:])), 'Strictly increasing months')
    for a in pairs:
        require(isinstance(a, np.ndarray) and a.shape in ((64, 2), (512, 2))
                and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                'Complete finite price-output pairs in native address order')
    # An ordinary row uses [d-1,d], a delayed row [d-2,d-1,d].
    return [(d-(2 if len(a) == 512 else 1), d) for a, d in zip(pairs, dates, strict=True)]


def indices(digits, pairs, endings):
    """Return one parent-major row address per path and target month.

    Column zero of digits represents min(endings)-2. Columns for missing
    target months still carry innovations. The opening letter is most
    significant and the target letter varies fastest.
    """
    windows = _layout(pairs, endings)
    first = windows[0][1]-2
    digits = np.asarray(digits)
    require(digits.ndim == 2 and digits.shape[1] == windows[-1][1]-first+1
            and digits.dtype.kind in 'iu' and (digits >= 0).all() and (digits < 8).all(),
            'An integer letter 0 through 7 for each calendar month and path')
    out = np.empty((len(digits), len(windows)), dtype=np.intp)
    for k, (start, end) in enumerate(windows):
        # Promote before base-eight accumulation, even for int8 source digits.
        out[:, k] = digits[:, start-first]
        for d in range(start+1, end+1):
            out[:, k] *= 8
            out[:, k] += digits[:, d-first].astype(np.intp, copy=False)
    return out


def exact(pairs, endings):
    """Expected population covariance across the dates of one shared draw.

    The covariance with divisor n equals the sum of the unordered pairwise
    difference products divided by n**2. Given the shared letters of a pair
    of dates, their remaining letters are independent. The shared block is
    a suffix of the earlier address and a prefix of the later address.
    """
    windows = _layout(pairs, endings)
    n = len(pairs)
    means, centered, within = [], [], []
    for row in pairs:
        values = row.astype(float, copy=False)
        mean = values.mean(axis=0)
        a = values-mean
        means.append(mean)
        centered.append(a)
        within.append(float(np.mean(a[:, 0]*a[:, 1])))
    terms = []
    for j, (start, _) in enumerate(windows):
        for i in range(j):
            dp, dq = means[i]-means[j]
            shared = windows[i][1]-start+1
            cross = 0.
            if shared > 0:
                groups = 8**shared
                left = centered[i].reshape(-1, groups, 2).mean(0)
                right = centered[j].reshape(groups, -1, 2).mean(1)
                cross = float(np.mean(left[:, 0]*right[:, 1]+left[:, 1]*right[:, 0]))
            terms.append(fsum((dp*dq, within[i], within[j], -cross)))
    result = fsum(terms)/(n*n)
    require(np.isfinite(result), 'Finite shared-calendar covariance expectation')
    return result
