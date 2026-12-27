"""#644. Inventory signs and an exceedance bound from dated branch marginals."""

from fractions import Fraction
import math
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT / 'references/lc_evidence_dispatch_distribution_20261228.json'
FILES = [REG, Path(__file__).resolve()]
THRESHOLD = read(REG)['threshold']
MONTHS = 22
BRANCHES = (64, 512)
GRID = max(BRANCHES)
TARGET = 11


def _counts(values):
    stock = values[:,2]
    negative = int(np.count_nonzero(stock < -THRESHOLD))
    positive = int(np.count_nonzero(stock > THRESHOLD))
    return negative, len(stock)-negative-positive, positive


def _real_panel(values, rows):
    return (isinstance(values, np.ndarray) and not np.ma.isMaskedArray(values)
            and values.ndim == 2 and values.shape[0] in rows and values.shape[1] == 4
            and values.dtype.kind in 'fiu' and np.isfinite(values).all())


def check(samples, actual):
    """Compare inventory signs and bound at least 11 builds without assuming independence."""
    require(type(samples) is list and len(samples) == MONTHS and _real_panel(actual, (MONTHS,)),
            'Complete 22-date monthly inventory panel')
    require(all(_real_panel(values, BRANCHES) for values in samples), 'Each date needs complete finite reduced support')
    # On the common integer grid a date has the same total weight at either depth.
    weights = np.array([_counts(values) for values in samples], dtype=np.int64)
    weights *= np.array([GRID//len(values) for values in samples], dtype=np.int64)[:,None]
    positive = sorted(weights[:,2].tolist(), reverse=True)
    remaining = sum(positive)
    bounds = []
    for k in range(TARGET):
        bounds.append(Fraction(remaining, GRID*(TARGET-k)))
        remaining -= positive[k]
    omitted = min(range(TARGET), key=bounds.__getitem__)
    bound = min(1,bounds[omitted])
    upper = float(bound)
    if upper < bound:
        upper = math.nextafter(upper, 1.)
    return dict(observed=list(_counts(actual)), possible=np.count_nonzero(weights,axis=0).tolist(),
                expected=(weights.sum(axis=0)/GRID).tolist(),
                upper=upper, omitted=omitted)
