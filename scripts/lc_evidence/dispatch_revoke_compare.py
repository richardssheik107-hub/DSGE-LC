"""#667. Exercise withdrawn at the target after the signed #664 opening decisions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_advance_compare as advance
from .record import require


FILES = [*advance.FILES, Path(__file__).resolve()]
KEYS, EXTRA, PREV = advance.KEYS, advance.EXTRA, advance.PREV


def _original(t, x, v):
    """Read the ordinary allocation without permitting a deferral or rollover."""
    require(x.shape == (len(x), 27) and v.shape == (len(x), 32), 'Original #607 coordinates')
    z = t.allocation(x, v)
    require(not {'option', 'xi', 'mu_upper', 'mu_lower'}.intersection(z)
            and all(np.all(np.asarray(z[k]) == 0.) for k in ('defer', 'backlog') if k in z),
            'Withdrawal permits neither a fresh option nor a carried deferral')
    return z


def paths(problem, x, v, X, V, Z, W):
    """Return original D, withdrawn A0 and the #664-format A0 minus D table.

    Preserve all #664 decisions before j. The surprise at j opens no new
    choice at j-1, so the conditional comparison checks transitions and flows
    without testing earlier Euler equations against the replacement children.
    The caller supplies signed inputs, including the #666 continuation audit.
    """
    t, j = problem.inner, problem.j
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5
            and len(Z) == len(W) == 5-j and np.array_equal(Z[0], X[j]),
            'Inherit all 27 announced target coordinates with the fixed terminal date')
    for i, (s, u) in enumerate(zip(Z, W, strict=True)):
        advance.compare._real(s, (8**(j+i), 27))
        advance.compare._real(u, (8**(j+i), 32))

    # Reconstruct the signed prefix and its market denominators independently
    # of the withdrawal. Only the common pre-target decisions may be reused.
    baseline, _, announced = advance.paths(problem, x, v, X, V)
    states, controls = [*X[:j], *Z], [*V[:j], *W]
    # #664 comparison uses one additional coordinate at each of two dates.
    # Zero padding is confined to that read-only accounting interface.
    states[j+1] = np.column_stack((Z[1], np.zeros(len(Z[1]))))
    controls[j] = np.column_stack((W[0], np.zeros(len(W[0]))))

    def allocate(s, u):
        require(np.all(s[:, 27:] == 0.) and np.all(u[:, 32:] == 0.), 'Zero-only ledger padding')
        z = _original(t, s[:, :27], u[:, :32])
        return dict(z, defer=np.zeros(len(s)), backlog=np.zeros(len(s)))

    view = SimpleNamespace(inner=t, j=j, allocation=allocate)
    before, after, table = advance.paths(view, x, v, states, controls)
    # The comparison already rebuilt the history through j+1. Check every
    # remaining #666 link in its native dimensions through the original leaf.
    for i in range(1, len(Z)-1):
        z = _original(t, Z[i], W[i])
        expected = t.m.successors(Z[i], z)[:, 1::2].reshape(-1, 27)
        advance.check(expected-Z[i+1])
    inherited = (*PREV, 'old_ratio', 'old_base', 'new_base', 'new_scale')
    require(np.array_equal(before, baseline)
            and all(np.array_equal(table[k], announced[k]) for k in inherited),
            'Identical baseline and pre-withdrawal denominators')
    require(all(np.all(table[k] == 0.) for k in ('defer', 'backlog', 'next_defer', 'next_backlog')),
            'No option quantity after withdrawal')
    return before, after, table
