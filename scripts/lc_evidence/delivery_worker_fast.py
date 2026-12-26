"""Optional #575 acceleration for canonical #573 Schur terminal blocks."""
from contextlib import contextmanager
from functools import partial
from inspect import getclosurevars
from pathlib import Path
from types import FunctionType, SimpleNamespace

from . import delivery_leaf_check as parity, delivery_leaf_fast as base, delivery_worker_kkt as kkt, live_tree
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_worker_fast_20261226.json'
FILES = list(dict.fromkeys([*kkt.FILES, *parity.FILES, REG, Path(__file__).resolve()]))


class _AllocationProxy:
    """Retain worker slack from the allocation already consumed by #515."""

    def __init__(self, tree):
        self.tree = tree
        self.slack = None

    def __getattr__(self, name):
        return getattr(self.tree, name)

    def allocation(self, x, v):
        require(self.slack is None, 'The fast leaf must use one actual allocation')
        z = self.tree.allocation(x, v)
        self.slack = kkt.slack(self.tree, z)
        return z


def leaf(t, x, v):
    """Scaled #573 terminal residual for real or complex inputs."""
    view = _AllocationProxy(t)
    r = base.leaf(view, x, v)
    require(view.slack is not None, 'Missing worker slack from the fast leaf')
    r[:, kkt.LEAF_ROW] = kkt.terminal.project(view.slack, r[:, kkt.LEAF_ROW], t.m.c0.output)
    return r


def leaf_block(t, x, v):
    view = SimpleNamespace(ns=t.ns, nu=t.nu, residual=partial(leaf, t))
    return live_tree.Tree.block(view, x, v, None)


def _installed_on(t, method, name):
    return (isinstance(method, FunctionType) and method.__module__ == kkt.__name__
            and method.__qualname__ == f'installed.<locals>.{name}'
            and getclosurevars(method).nonlocals.get('t') is t)


@contextmanager
def accelerated(t):
    """Reroute terminal derivative blocks only while canonical elimination runs."""
    equation, residual = t.equations, t.residual
    require(_installed_on(t, equation, 'worker_equations') and _installed_on(t, residual, 'worker_residual'),
            'Install the #573 worker equations first')
    baseline, eliminate = t.block, t.eliminate
    require('block' not in vars(t) and getattr(baseline, '__func__', None) is live_tree.Tree.block
            and getattr(eliminate, '__func__', None) is live_tree.Tree.eliminate,
            'Use the original #573 Schur methods without any acceleration')
    missing = object()
    prior_eliminate = vars(t).get('eliminate', missing)
    counts = dict(blocks=0, checked=0, parents=0)

    def select(x, v, child):
        if child is not None:
            counts['parents'] += 1
            return baseline(x, v, child)
        response = leaf_block(t, x, v)
        if counts['blocks'] % 128 == 0 or len(x) < 84:
            parity.same(response, baseline(x, v, None))
            counts['checked'] += 1
        counts['blocks'] += 1
        return response

    def fast_eliminate(x, v):
        require('block' not in vars(t) and t.block == baseline and t.equations is equation and t.residual is residual,
                'Original #573 equations must stay installed during elimination')
        try:
            t.block = select
            return eliminate(x, v)
        finally:
            vars(t).pop('block', None)
            require(t.block == baseline, 'Restore canonical block after elimination')

    try:
        t.eliminate = fast_eliminate
        yield counts
    finally:
        if prior_eliminate is missing:
            vars(t).pop('eliminate', None)
        else:
            t.eliminate = prior_eliminate
        require(t.eliminate == eliminate and t.block == baseline, 'Restore original worker Schur methods')
