"""#657. Score first-report quantity centers and intervals on unchanged branches."""

from pathlib import Path

import numpy as np

from . import dispatch_joint_screen as screen
from .record import require


FILES = [*screen.FILES, Path(__file__).resolve()]
COLS = ('P', 'Q', 'PQ', 'PQB')
MODES = ('sign', 'close')
COORDS = (0, 1, 3)


def _numeric(value, name):
    x = np.asarray(value)
    require(x.dtype.kind in 'fiu', f'{name} must be numeric')
    with np.errstate(over='ignore'):
        x = x.astype(float, copy=False)
    require(np.isfinite(x).all(), f'{name} must be finite')
    return x


def _reduce(mask):
    price, volume, basis = mask.T
    joint = price & volume
    return [price.any(), volume.any(), joint.any(), (joint & basis).any()]


def _matches(rows, target):
    sign = screen.prior.directions(rows) == screen.prior.directions(target)
    with np.errstate(over='ignore'):
        close = sign & (np.abs(rows - target) <= screen.BAND)
    return sign, close


def _pack(rows):
    result = {}
    for mode, raw in zip(MODES, zip(*rows, strict=True), strict=True):
        hits = np.asarray(raw, dtype=bool)
        counts = dict(zip(COLS, map(int, hits.sum(axis=0)), strict=True))
        result[mode] = dict(counts=counts, hits=hits)
    return result


def score(samples, truth, lo=None, hi=None):
    """Compare aligned 13- or 22-date samples in P, Q, I, log(F/P) order.

    P, Q and I are log changes. Optional closed bounds are for the Q log
    change and contain its first-report center. Within each date, each column
    asks for one original branch satisfying all listed coordinates. ``sign``
    uses the direction bins in #653, and ``close`` also requires absolute
    errors of at most 0.01 in each coordinate. The interval score permits any
    Q observation in its interval with P and B observations held fixed.

    ``center`` and ``interval`` each hold mode-specific counts and ordered
    date-by-column Boolean arrays. ``interval`` is None without bounds.
    """
    observed = _numeric(truth, 'Observations')
    n = len(samples)
    require(n in (13, 22) and observed.shape == (n, 4), 'Complete aligned observations')
    require((lo is None) == (hi is None), 'Supply both Q interval bounds')
    with_interval = lo is not None
    if with_interval:
        lower = _numeric(lo, 'Lower Q bounds')
        upper = _numeric(hi, 'Upper Q bounds')
        require(lower.shape == upper.shape == (n,), 'One Q interval per date')
        require(((lower <= observed[:, 1]) & (observed[:, 1] <= upper)).all(),
                'Each Q center must lie in its closed interval')

    center, interval = [], []
    for date, (sample, actual) in enumerate(zip(samples, observed[:, COORDS], strict=True)):
        block = _numeric(sample, 'Monthly branches')
        require(block.ndim == 2 and block.shape[1] == 4 and len(block) > 0,
                'Each date needs at least one complete branch')
        rows = block[:, COORDS]
        center.append([_reduce(mask) for mask in _matches(rows, actual)])
        if with_interval:
            # If the interval reaches a branch's direction bin, its nearest
            # point lies in that bin and minimizes the absolute Q error.
            targets = np.broadcast_to(actual, rows.shape).copy()
            targets[:, 1] = np.clip(rows[:, 1], lower[date], upper[date])
            interval.append([_reduce(mask) for mask in _matches(rows, targets)])

    return dict(n=n, columns=COLS, center=_pack(center), interval=_pack(interval) if with_interval else None)
