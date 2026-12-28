"""#688. Upper bound on path dispersion under a shared monthly calendar."""

from math import inf, isqrt, nextafter
from pathlib import Path

import numpy as np

from . import dispatch_draw_count as calendar
from .record import require


FILES = [*calendar.FILES, Path(__file__).resolve()]
LETTERS = calendar.LETTERS
CENTER_BITS, CENTER_STEPS = 48, 44


def _grid(rows):
    ratios = [[x.as_integer_ratio() for x in row] for row in rows]
    denominator = max(q for row in ratios for _, q in row)
    values = [[p * (denominator // q) for p, q in row] for row in ratios]
    origin = min(min(row) for row in values)
    # Translation is exact. Extra binary places permit centers between even
    # two adjacent points of the original integer grid.
    grids = [np.broadcast_to(np.array([(v - origin) << CENTER_BITS for v in row], dtype=object)
                             .reshape(-1, LETTERS, LETTERS), (LETTERS, LETTERS, LETTERS)) for row in values]
    return grids, denominator << CENTER_BITS, (max(max(row) for row in values) - origin) << CENTER_BITS


def _maximum(grids, dates, center):
    # State stores the best squared sum and the corresponding sum of values
    # for each ordered pair of latest calendar letters.
    shape = (LETTERS, LETTERS)
    score = np.zeros(shape, dtype=object)
    total = np.zeros(shape, dtype=object)
    previous = dates[0] - 1
    for grid, day in zip(grids, dates, strict=True):
        missing = day - previous - 1
        if missing == 1:
            month = np.arange(LETTERS)
            best = score.argmax(axis=0)
            score = np.broadcast_to(score[best, month, None], shape)
            total = np.broadcast_to(total[best, month, None], shape)
        elif missing >= 2:
            best = score.argmax()
            score = np.full(shape, score.flat[best], dtype=object)
            total = np.full(shape, total.flat[best], dtype=object)
        shifted = grid - center
        candidates = score[:, :, None] + shifted * shifted
        best = candidates.argmax(axis=0)[None, :, :]
        score = np.take_along_axis(candidates, best, axis=0)[0]
        total = np.take_along_axis(total[:, :, None] + grid, best, axis=0)[0]
        previous = day
    best = score.argmax()
    return score.flat[best], total.flat[best]


def _upward_sqrt(squared, n, scale):
    root = isqrt(squared // n)
    if n * root**2 < squared:
        root += 1
    try:
        result = root / scale
    except OverflowError:
        return inf
    num, den = result.as_integer_ratio()
    return nextafter(result, inf) if num * scale < root * den else result


def envelope(rows, endings):
    """Bound the maximum path standard deviation with denominator n.

    A 64-row month uses calendar letters at d-1,d, and a 512-row month
    uses d-2,d-1,d. The last letter varies fastest. For any fixed center c,
    the maximum path sum of (x-c)^2 divided by n bounds every path variance.
    Search for a better center with a subgradient of the maximal sum. The
    best evaluated center gives an upper bound even if the search stops
    before the minimum. Integer arithmetic and upward rounding preserve it.
    """
    n = len(rows)
    require(n > 0 and len(endings) == n, 'At least one month and one ending per row')
    require(all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in endings),
            'Integer calendar endings')
    dates = tuple(int(v) for v in endings)
    require(all(a < b for a, b in zip(dates[:-1], dates[1:], strict=True)), 'Strictly increasing calendar endings')
    require(all(isinstance(v, np.ndarray) and v.dtype.kind == 'f' and v.shape in ((64,), (512,))
                and np.isfinite(v).all() for v in rows), 'Finite float values for each full monthly grid')
    if n == 1:
        return 0.

    grids, scale, upper = _grid(rows)
    lower = 0
    best = None
    for _ in range(CENTER_STEPS):
        center = (lower + upper) // 2
        squared, path_total = _maximum(grids, dates, center)
        best = squared if best is None else min(best, squared)
        slope = n * center - path_total
        if slope == 0 or upper - lower <= 1:
            break
        if slope > 0:
            upper = center
        else:
            lower = center
    return _upward_sqrt(best, n, scale)
