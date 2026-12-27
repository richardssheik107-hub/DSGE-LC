"""Compare #637 worker breaches to #638 bindings on the stored terminal layer.

The caller authenticates the first sign's addresses and the accepted both tree.
Do not expand collateral twins, add a second sign or count dynamic constraints.
"""
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import dispatch_terminal_guard as guard
from .record import require


FILES = [*guard.FILES, Path(__file__).resolve()]
PREVIOUS = 254
BATCH = 768


def _addresses(previous):
    require(isinstance(previous, (Sequence, np.ndarray))
            and not isinstance(previous, (str, bytes, bytearray))
            and (not isinstance(previous, np.ndarray) or previous.ndim == 1)
            and len(previous) == PREVIOUS, 'All 254 addresses for one opening sign')
    require(all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
                and 0 <= int(i) < 8**guard.H for i in previous), 'Zero-based stored terminal addresses')
    indexes = np.asarray(previous, dtype=np.intp)
    require(len(np.unique(indexes)) == PREVIOUS, 'No repeated terminal address')
    return np.sort(indexes)


def inspect(t, x, v, previous):
    """Count binding, newly binding, and strictly released worker debt positions.

    A breach below -tol is neither a binding nor a release. Keep its magnitude
    in floor_error even if the caller supplies an unaccepted tree.
    """
    old = _addresses(previous)
    require(all(isinstance(layers, (list, tuple)) and len(layers) == guard.H+1
                and all(isinstance(a, np.ndarray) for a in layers) for layers in (x, v)),
            'Six transitions and an opening layer')
    guard._layout(x, v)
    tol = guard.screen.ck.threshold('raw')
    bound = retained = freed = 0
    floor_error = 0.
    for start in range(0, len(x[-1]), BATCH):
        stop = min(start+BATCH, len(x[-1]))
        z = t.allocation(x[-1][start:stop], v[-1][start:stop])
        bonds = z.get('next_bonds')
        require(isinstance(bonds, np.ndarray) and bonds.shape == (stop-start, 4)
                and bonds.dtype.kind == 'f' and np.isfinite(bonds).all(),
                'Four finite terminal bond faces per stored node')
        room = guard.worker.slack(t.m, z)
        require(room.shape == (stop-start,) and np.isfinite(room).all(), 'Finite worker slack')
        touched = np.abs(room) <= tol
        prior = old[(old >= start) & (old < stop)]-start
        bound += int(np.count_nonzero(touched))
        retained += int(np.count_nonzero(touched[prior]))
        freed += int(np.count_nonzero(room[prior] > tol))
        floor_error = max(floor_error, -float(room.min()))
    return dict(previous=len(old), bound=bound, retained=retained, added=bound-retained,
                freed=freed, floor_error=floor_error)
