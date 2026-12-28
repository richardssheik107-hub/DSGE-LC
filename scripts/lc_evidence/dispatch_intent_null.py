"""#673. Compare signed continuations where a one-time right is unused."""
from pathlib import Path

import numpy as np

from . import dispatch_titles_rows as titles
from .record import require


FILES = [*titles.FILES, Path(__file__).resolve()]


def _pair(option_x, option_v, ordinary_x, ordinary_v, amount):
    """Each target's descendants occupy one contiguous block at every depth."""
    n = len(amount)
    exact = amount == 0.
    tiny = (~exact) & (np.abs(amount) <= 1.e-8)
    titles._same(option_x[1][:, 27]-np.repeat(amount, 8))
    result = dict(total=n, exact=int(exact.sum()), tiny=int(tiny.sum()),
                  other=int((~(exact | tiny)).sum()))
    maxima = np.zeros((n, 2))
    for h, (s, u, x, v) in enumerate(zip(option_x, option_v, ordinary_x, ordinary_v, strict=True)):
        # Neither the added target choice nor next month's repayment coordinate
        # is a common variable. Compare every shared coordinate, including leaves.
        for col, (new, baseline) in enumerate(((s[:, :27], x), (u[:, :32], v))):
            delta = np.abs(new-baseline).reshape(n, 8**h, -1)
            maxima[:, col] = np.maximum(maxima[:, col], delta.max(axis=(1, 2)))
    require(np.isfinite(maxima).all(), 'Finite differences at every depth')
    for prefix, mask in (('', exact), ('tiny_', tiny)):
        for k, name in enumerate(('state', 'control')):
            result[prefix+name] = float(maxima[mask, k].max(initial=0.))
    return result


def check(t, x, v, j, prob, X, V, U, W, Z, Y):
    """Measure common-coordinate drift from target to terminal, without a verdict.

    Inputs use the #672 order D, A, S, A0. S stores u/qref, A stores xi.
    Counts refer to target addresses. Empty groups have count and peaks zero.
    Tiny uses 0 < abs(u) <= 1e-8 in model quantity units. Reported peaks are
    unrounded absolute differences in the original saved coordinates.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and prob.j == j and prob.inner is t and prob.m is m
            and m.e == m.late == .25 and np.isfinite(m.qref) and m.qref > 0.
            and np.array_equal(t.prob, np.full(8, .125)), 'Registered exercise date and kernel')
    titles._layout(x, v, 0)
    titles._layout(X, V, 0, j)
    titles._layout(U, W, j, j)
    titles._layout(Z, Y, j)
    require(np.array_equal(prob.start, x[0]) and np.array_equal(X[0], x[0])
            and np.array_equal(U[0], x[j]) and np.array_equal(Z[0], X[j]),
            'Common initial and pairwise inherited states')
    surprise = W[0][:, 32]*m.qref
    cap = (1.-m.e)*(1.-m.late)*X[j][:, 5]
    announced = titles._real(prob.allocation(X[j], V[j])['defer'], (8**j,))
    titles._same(announced-np.clip(V[j][:, 32]*m.qref, 0., cap))
    return dict(S_minus_D=_pair(U, W, x[j:], v[j:], surprise),
                A_minus_A0=_pair(X[j:], V[j:], Z, Y, announced))
