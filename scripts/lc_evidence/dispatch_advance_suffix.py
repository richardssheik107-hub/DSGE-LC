"""#664. Reopen the physical #659 forest from the announced target onward."""
from pathlib import Path

import numpy as np

from . import (dispatch_defer_derivative as derivative, dispatch_defer_edges as edges,
               dispatch_defer_faces as faces, dispatch_defer_problem as prior)
from .record import require


FILES = list(dict.fromkeys([*prior.FILES, *edges.FILES, *faces.FILES, *derivative.FILES,
                            Path(__file__).resolve()]))
peak, combine = edges.peak, edges.combine
OPTION = {'xi', 'mu_upper', 'mu_lower'}


def _real(value, shape):
    require(isinstance(value, np.ndarray) and value.shape == shape
            and value.dtype.kind in 'fiu' and np.isfinite(value).all(),
            'Complete finite signed #664 arrays')
    return value


def _layout(problem, X, V, lower):
    j = problem.j
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5,
            'Complete four-step tree with one registered target')
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        _real(x, (8 ** i, 27 + int(i == j + 1)))
        _real(v, (8 ** i, 32 + int(i == j)))
    _real(lower, (8 ** j, 27))
    m = problem.inner.m
    require(m.e == m.late == .25 and np.isfinite([m.qref, m.pref]).all()
            and min(m.qref, m.pref) > 0., 'Original #659 option and normalization')
    return j


def _projection(m, x, xi):
    cap = (1. - m.e) * (1. - m.late) * x[:, 5] / m.qref
    require((cap > 0.).all(), 'Positive unmade first lot')
    u = np.clip(xi, 0., cap)
    return m.qref * u, m.pref * np.maximum(xi - cap, 0.), m.pref * np.maximum(-xi, 0.)


class _Suffix(prior.Forest):
    """Original #659 routines evaluated at the supplied, already-formed suffix."""

    def __init__(self, problem, lower):
        self.announced = problem
        self.inner = problem.inner
        self.m = self.inner.m
        self.lower = lower
        self.comparison = {}

    def compare(self, reference, actual, target):
        extra = OPTION if target else set()
        require(set(actual) == set(reference) | extra and not set(reference) & extra,
                'Same physical allocation fields with target-only projection fields')
        for name, value in reference.items():
            wanted = np.asarray(value)
            candidate = np.asarray(actual[name])
            _real(candidate, wanted.shape)
            combine(self.comparison, {'advance_allocation': peak(candidate - wanted)})

    def allocation(self, x, v):
        reference = super().allocation(x, v)
        # A 33-column control here holds physical u/qref. Compare against the
        # actual saved xi separately on both signed target faces.
        if v.shape[1] == 32:
            self.compare(reference, self.announced.allocation(x, v), False)
        return reference


def _option(reference, x, v, child):
    m = reference.m
    n = len(x)
    xi = v[:, 32]
    amount, upper, lower = _projection(m, x, xi)
    physical = np.column_stack((v[:, :32], amount / m.qref))
    z = reference.allocation(x, physical)
    submitted = reference.announced.allocation(x, v)
    reference.compare(z, submitted, True)

    explicit = _real(m.successors(x, z), (n, 16, 27))
    y = np.column_stack((explicit.reshape(-1, 27), np.repeat(amount, 16)))
    choices = np.repeat(child, 2, axis=0)
    f = reference.allocation(y, choices)
    g, errors = derivative.audit(reference.inner, x, z, f)

    xi_saved, hi_saved, lo_saved, u_saved = (
        _real(submitted[k], (n,)) for k in ('xi', 'mu_upper', 'mu_lower', 'defer'))
    stationarity = g + m.pref * (xi - amount / m.qref)
    combine(errors, dict(
        advance_xi=peak(xi_saved - xi),
        advance_defer=peak(u_saved - amount, z['defer'] - amount),
        advance_multiplier=peak(hi_saved - upper, lo_saved - lower),
        advance_stationarity=peak(stationarity, g + hi_saved - lo_saved),
        advance_stationarity_scaled=peak(stationarity / m.pref),
    ))

    f_announced = reference.announced.allocation(y, choices)
    for scaled, label in ((False, 'raw'), (True, 'scaled')):
        target = stationarity / m.pref if scaled else stationarity
        for full, use in ((False, slice(1, None, 2)), (True, slice(None))):
            old = reference.equations(x, z, {k: a[use] for k, a in f.items()}, scaled, full)
            new = _real(reference.announced.equations(
                x, submitted, {k: a[use] for k, a in f_announced.items()}, scaled, full), (n, 33))
            combine(errors, {'advance_kernel_' + label: peak(new[:, :32] - old[:, :32]),
                             'advance_option_row_' + label: peak(new[:, 32] - target)})
    return errors, derivative.faces(m, x, z, g)


def audit(problem, X, V, lower):
    """Return maxima, strict minima, census counts and target quantity-face counts.

    X and V are the complete #664 tree. Lower is its signed lowest-collateral
    target state, shape (8**problem.j, 27). The caller owns prefix equations and
    the acceptance verdict. This suffix audit checks both signed target endpoints
    and all 16 children per endpoint, using the old physical #659 equations.
    """
    j = _layout(problem, X, V, lower)
    reference = _Suffix(problem, lower)
    amount, _, _ = _projection(reference.m, X[j], V[j][:, 32])
    controls = [np.column_stack((V[j][:, :32], amount / reference.m.qref)), *V[j + 1:]]

    maxima, minima, branches = edges.audit(reference, X[j:], controls)
    other, strict, counts = faces.audit(reference, X[j:], controls)
    combine(maxima, other)
    combine(minima, strict, True)
    require(branches['roots'] == counts['roots'] == len(lower)
            and counts['terminal_nodes'] == 4 * branches['leaves']
            and counts['nodes'] == 4 * (branches['parents'] + branches['leaves']) - 2 * branches['roots'],
            'Complete signed suffix and terminal censuses')

    choices = []
    for x in (lower, X[j]):
        checks, mask = _option(reference, x, V[j], V[j + 1])
        combine(maxima, checks)
        choices.append(mask)
    require(all(np.array_equal(mask, choices[1][key]) for key, mask in choices[0].items()),
            'Both signed faces preserve the option on every target node')
    choice = {key: int(mask.sum()) for key, mask in choices[0].items()}
    require(sum(choice.values()) == len(lower), 'One quantity face per target node')
    combine(maxima, reference.comparison)
    counts = dict(branches, **counts, option_endpoints=2 * len(lower), option_edges=32 * len(lower))
    return maxima, minima, counts, choice
