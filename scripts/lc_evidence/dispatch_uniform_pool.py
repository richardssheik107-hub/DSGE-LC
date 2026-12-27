"""Reduce the eight matched opening pairs in the #645 uniform terminal audit."""
from pathlib import Path

import numpy as np

from .record import ROOT, require


REG = ROOT / 'references/lc_evidence_dispatch_uniform_20261228.json'
FILES = [REG, Path(__file__).resolve()]
DEPTHS = ('four', 'five', 'six')
TOL = 1.e-10


def pool(rows):
    """Return only aggregate direction, adjacent-depth changes and draw counts.

    The caller has already verified the receipts for each pair. An unsuccessful
    pair or a missing six-step mean blocks the entire comparison.
    """
    require(len(rows) == 8 and all(type(row['pair']) is int and row['pair'] == k
                                   and type(row['passed']) is bool for k, row in enumerate(rows)),
            'Eight ordered opening pairs with explicit verdicts')
    if not all(row['passed'] for row in rows) or any(row['six'] is None for row in rows):
        return None

    values = np.asarray([[row[depth] for depth in DEPTHS] for row in rows])
    require(values.shape == (8, 3, 4) and values.dtype.kind in 'fiu' and np.isfinite(values).all(),
            'Four finite real coordinates per pair and depth')
    means = values.mean(axis=0, dtype=float)
    changes = np.abs(np.diff(means, axis=0))
    require(np.isfinite(means).all() and np.isfinite(changes).all(), 'Finite pooled change')
    signs = (means > TOL).astype(int) - (means < -TOL).astype(int)
    draws = (values[:, :, 2] < -TOL).sum(axis=0)
    return dict(signs=signs.tolist(), changes=changes.tolist(), draws=draws.tolist())
