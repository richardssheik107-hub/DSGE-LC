"""#714. Original Newton direction at the already installed exposure cap."""
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_exposure_20261228.json'
FILES = [Path(__file__).resolve(), REG]
PLAN = read(REG)
DEPTH, ITERATIONS, BACKTRACK, INTERNAL = 4, 18, 10, 1.e-10
FAILURES = (ValueError, ArithmeticError, RuntimeWarning, np.linalg.LinAlgError)


def _measure(t, x, v):
    status = t.measure(x, v)
    require(all(np.isfinite(status[k]) and status[k] >= 0. for k in ('limit', 'merit')),
            'Finite original correction measures')
    return status


def correct(t, x, v):
    """Return the last accepted tree, its measurement trace, and stop reason.

    A numerical failure at the starting measurement leaves the trace empty.
    No initialization, constraint installation, or economic audit occurs here.
    """
    require((PLAN['depth'], PLAN['iterations'], PLAN['backtrack'], PLAN['internal'])
            == (DEPTH, ITERATIONS, BACKTRACK, INTERNAL), 'Registered exposure correction controls')
    require(len(x) == len(v) == DEPTH+1, 'Complete four-step exposure tree')
    for i, (state, control) in enumerate(zip(x, v, strict=True)):
        require(all(isinstance(a, np.ndarray) and a.shape == (8**i, n)
                    and a.dtype.kind in 'fiu' and np.isfinite(a).all()
                    for a, n in [(state, 27), (control, 32)]), f'Complete original tree layer {i}')

    try:
        status = _measure(t, x, v)
    except FAILURES as error:
        return x, v, [], type(error).__name__
    trace = [dict(alpha=0., **status)]
    stop = 'cap'
    for _ in range(ITERATIONS):
        if status['limit'] <= INTERNAL:
            break
        try:
            step = t.eliminate(x, v)
        except FAILURES as error:
            stop = type(error).__name__
            break
        for j in range(BACKTRACK+1):
            alpha = 2.**(-j)
            try:
                a, b = t.trial(x, v, step, alpha)
                trial = _measure(t, a, b)
            except FAILURES:
                continue
            if trial['merit'] < status['merit']:
                x, v, status = a, b, trial
                trace.append(dict(alpha=alpha, **status))
                break
        else:
            stop = 'backtrack'
            break
    if status['limit'] <= INTERNAL:
        stop = 'internal'
    return x, v, trace, stop
