"""#573. Solve the original signed tree with the worker debt-floor KKT rows."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import live_arrival as original, live_credit as dynamic, live_tree, live_worker as terminal
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_worker_kkt_20261226.json'
FILES = list(dict.fromkeys([*original.FILES, *terminal.FILES, REG, Path(__file__).resolve()]))
DYNAMIC_ROW = 6
LEAF_ROW = 10


def slack(t, z):
    """Worker's next-period bond face above the original finite borrowing limit."""
    return z['next_bonds'][:, 0]-t.m.p.debt_floors[0]


def unchanged(t):
    require(t.closure == 'worker' and not t.extra and t.lam == 1.
            and (t.ns, t.nu, t.m.npositive) == (27, 32, 24)
            and np.array_equal(t.fixed, np.delete(np.arange(26), [3, 4, 7])) and t.consumption == 9,
            'Original #441 worker closure')
    require(np.isfinite([t.m.c0.output, t.m.p.beta, t.m.p.debt_floors[0]]).all()
            and min(t.m.c0.output, t.m.p.beta) > 0., 'Original positive scaling units and finite worker floor')
    require(getattr(t.equations, '__func__', None) is dynamic.equations
            and getattr(t.residual, '__func__', None) is dynamic.residual,
            'Original #441 equilibrium equations with the downstream debt projection')
    require('block' not in vars(t) and getattr(t.block, '__func__', None) is live_tree.Tree.block
            and getattr(t.eliminate, '__func__', None) is live_tree.Tree.eliminate,
            'Use the canonical Schur block without #515 terminal acceleration')


@contextmanager
def installed(t):
    """Install the dynamic E35.W and #422 terminal worker projections for one solve."""
    unchanged(t)
    equations, residual = t.equations, t.residual
    saved = {name:vars(t)[name] for name in ('equations', 'residual') if name in vars(t)}

    def worker_equations(x, z, future, scaled):
        r = equations(x, z, future, scaled)
        r[:, DYNAMIC_ROW] = dynamic.euler(
            slack(t, z), r[:, DYNAMIC_ROW], t.m.c0.output, t.m.p.beta, scaled)
        return r

    def worker_residual(x, v, child=None, scaled=True):
        r = residual(x, v, child, scaled)
        if child is None:
            z = t.allocation(x, v)
            r[:, LEAF_ROW] = terminal.project(slack(t, z), r[:, LEAF_ROW], t.m.c0.output)
        return r

    try:
        t.equations, t.residual = worker_equations, worker_residual
        yield t
    finally:
        for name in ('equations', 'residual'):
            vars(t).pop(name, None)
        vars(t).update(saved)
