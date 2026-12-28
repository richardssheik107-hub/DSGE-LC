"""#689. Original BOTH continuation after the scheduled production sign is known."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_revoke_audit as original
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_dispatch_contingent_20261228.json'
FILES = list(dict.fromkeys([*original.FILES, REG, Path(__file__).resolve()]))


class _Original:
    """Use the original kernel and verify that no menu survives in allocation."""

    def __init__(self, problem):
        self.problem = problem
        self.error = 0.

    def __getattr__(self, name):
        return getattr(self.problem.inner, name)

    def allocation(self, x, v):
        allocate = self.problem.inner.allocation
        z = allocate(x, v)
        if self.problem.allocation != allocate:
            submitted = self.problem.allocation(x, v)
            require(z.keys() == submitted.keys(), 'Original target and continuation allocations')
            difference = original.peak(*(original.edges._real(submitted[k], a.shape)-a
                                         for k, a in z.items()))
            self.error = max(self.error, difference)
        return z


def audit(problem, X, V, lower):
    """Audit the j..4 suffix of a complete tree with an already verified prefix.

    roots, parents and leaves count stored addresses. Each dynamic parent
    has two inherited collateral endpoints and 16 outgoing signs per endpoint.
    terminal_nodes counts all four leaf checks per stored address (both
    parent histories and both final collateral signs). The caller uses the
    original per-key cutoffs, strict minima and the separate solver limit.
    """
    t, j = problem.inner, problem.j
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5,
            'Complete four-step contingent tree')
    require(t.m is problem.m and t.clock is t.m and t.mode == 'near' and t.ix == 1
            and t.m.flex_k == t.m.u and not hasattr(t.m, 'guard_rho'),
            'Original i1_near BOTH continuation')
    for level, (x, v) in enumerate(zip(X, V, strict=True)):
        original.edges._real(x, (8**level, 27))
        original.edges._real(v, (8**level, 32+int(level == j-1)))
    original.edges._real(lower, (8**j, 27))

    # The original #666 continuation audit internally pads only zero-valued
    # bookkeeping columns. Its original leaf, risk and 32-row checks use the
    # unchanged model. In particular x17 here already holds the signed plan.
    view = SimpleNamespace(inner=_Original(problem), j=j, start=X[j], lower=lower)
    maxima, minima, branches, faces = original.audit(view, X[j:], V[j:])
    original.combine(maxima, {'menu_allocation': view.inner.error})
    require(branches['roots'] == faces['roots'] == 8**j and
            branches['edges'] == 32*((8**4-8**j)//7) and faces['terminal_nodes'] == 4*8**4,
            'Both inherited histories and every terminal sibling')
    return maxima, minima, {**branches, **faces}
