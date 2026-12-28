"""#666. Audit the original #607 continuation after withdrawal of the option."""
from pathlib import Path

import numpy as np

from . import (dispatch_defer_edges as edges, dispatch_defer_faces as faces,
               dispatch_defer_problem as prior)
from .record import require


FILES = list(dict.fromkeys([*prior.FILES, *edges.FILES, *faces.FILES, Path(__file__).resolve()]))
peak, combine = edges.peak, edges.combine


def _layout(problem, X, V):
    j = problem.j
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5 - j,
            'Complete continuation from the registered revocation target')
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        rows = 8 ** (j + i)
        edges._real(x, (rows, 27))
        edges._real(v, (rows, 32))
    start = edges._real(problem.start, (8 ** j, 27))
    edges._real(problem.lower, start.shape)
    require(np.array_equal(X[0], start), 'Fixed announced target state')


class _RevokedView(prior.Forest):
    """Supply zero deferral fields to legacy ledgers without adding coordinates."""

    def __init__(self, problem):
        self.inner = problem.inner
        self.m = self.inner.m
        self.lower = problem.lower
        self.maxima = {}

    def allocation(self, x, v):
        require((x[:, 27:] == 0.).all() and (v[:, 32:] == 0.).all(),
                'Zero-only compatibility coordinates in the audit view')
        z = self.inner.allocation(x[:, :27], v[:, :32])
        require(not z.keys() & {'defer', 'backlog', 'option', 'xi', 'mu_upper', 'mu_lower'},
                'Original #607 allocation without a deferral option')
        combine(self.maxima, {'revoke_booked_delivery': peak(
            z['due'] - x[:, 19], z['physical_delivery'] - z['ds'] - x[:, 19])})
        zero = np.zeros(len(x))
        result = dict(z, defer=zero, backlog=zero)
        if v.shape[1] == 33:
            result['revocation_root'] = zero
        return result

    def move(self, x, z):
        y = self.inner.move(x[:, :27], z)
        if 'revocation_root' in z:
            y = np.concatenate((y, np.zeros((*y.shape[:2], 1))), axis=2)
        return y

    def equations(self, x, z, future, scaled, full=False):
        r = super().equations(x, z, future, scaled, full)
        if 'revocation_root' in z:
            r = np.column_stack((r, np.zeros(len(x))))
        return r


def audit(problem, X, V):
    """Return maxima, strict minima, dynamic census and boundary census.

    X and V contain only the target and its continuation. The stored target is
    matched exactly to problem.start, and problem.lower supplies the other
    inherited collateral endpoint. The older #659 independent ledgers are used
    with the option absent. There is no quantity-choice stationarity condition.
    """
    _layout(problem, X, V)
    view = _RevokedView(problem)
    # #659 expects a temporary option column and one-period carry state.
    # Add fixed zeros only to fit its bookkeeping, with no option equation.
    states = [X[0], np.column_stack((X[1], np.zeros(len(X[1])))), *X[2:]]
    controls = [np.column_stack((V[0], np.zeros(len(V[0])))), *V[1:]]
    maxima, minima, branches = edges.audit(view, states, controls)
    other, strict, counts = faces.audit(view, states, controls)
    combine(maxima, other)
    combine(maxima, view.maxima)
    combine(minima, strict, True)

    roots, leaves = len(X[0]), len(X[-1])
    parents = sum(len(x) for x in X[:-1])
    require(branches['roots'] == counts['roots'] == roots and branches['leaves'] == leaves
            and branches['depth'] == len(X) - 1 and branches['parents'] == parents
            and branches['signed_parents'] == 2 * parents and branches['edges'] == 32 * parents
            and counts['terminal_nodes'] == 4 * leaves
            and counts['collateral_twins'] == 2 * (parents + leaves - roots)
            and counts['nodes'] == 4 * (parents + leaves) - 2 * roots,
            'Complete two-endpoint transition and terminal censuses')
    return maxima, minima, branches, counts
