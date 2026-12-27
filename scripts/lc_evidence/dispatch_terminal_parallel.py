"""#638. Keep the dynamic dispatch equations and apply the #422 worker leaf."""
from contextlib import ExitStack, contextmanager
from multiprocessing import shared_memory
from multiprocessing.util import Finalize
from pathlib import Path
from weakref import ref

import numpy as np

from . import dispatch_parallel as parallel, live_credit, live_worker
from .record import require


FILES = list(dict.fromkeys([*parallel.FILES, *live_worker.FILES,
                            Path(live_credit.__file__).resolve(), Path(__file__).resolve()]))
LEAF_ROW = 10


@contextmanager
def terminal(t):
    """Switch only the leaf financier target to its worker-budget projection."""
    require(t.closure == 'worker' and not t.extra and t.nu == 32
            and np.array_equal(t.fixed, np.delete(np.arange(26), [3, 4, 7])),
            'Original #636 worker closure and terminal owner rows')
    original = t.residual
    require(getattr(original, '__func__', None) is live_credit.residual
            and getattr(t.equations, '__func__', None) is live_credit.equations,
            'Original downstream projection and interior worker equation')
    scale, floor = t.m.c0.output, t.m.p.debt_floors[0]
    require(np.isfinite([scale, floor]).all() and scale > 0., 'Original worker budget scales')
    missing = object()
    saved = vars(t).get('residual', missing)

    def terminal_residual(x, v, child=None, scaled=True):
        r = original(x, v, child, scaled)
        if child is None:
            slack = t.allocation(x, v)['next_bonds'][:, 0] - floor
            r[:, LEAF_ROW] = live_worker.project(slack, r[:, LEAF_ROW], scale)
        return r

    try:
        t.residual = terminal_residual
        yield t
    finally:
        if saved is missing:
            del t.residual
        else:
            t.residual = saved


def _attach(stack, t, depth, name):
    deep = parallel.deep
    area = shared_memory.SharedMemory(name=name, create=False)
    deep.BLOCKS = {}
    stack.callback(parallel._detach, area)
    deep.WORK, deep.AREA = t, area
    deep.BLOCKS = deep.access(area, deep.layout(t, depth)[1])
    Finalize(None, stack.pop_all().close, exitpriority=10)


def _initialize(base, arm, signature, depth, name):
    t = parallel.live_arrival.system(base.parent, 1, 'near', 'A')
    with ExitStack() as worker:
        worker.enter_context(parallel.model.installed(t, arm))
        worker.enter_context(terminal(t))
        require(parallel._signature(t) == signature, 'Worker must reconstruct the same terminal equations')
        # The canonical block consumes the projected row, including on complex-step calls.
        _attach(worker, t, depth, name)


@contextmanager
def installed(t, base, arm, workers):
    """Reuse the #627 shared layout with the #422 residual on every worker."""
    require(type(workers) is int and 1 <= workers <= 8, 'One to eight Schur workers')
    require((t.ix, t.mode, t.closure, t.ns, t.nu) == (1, 'near', 'worker', 27, 32)
            and not t.extra and t.lam == 1. and arm == 'both', 'Registered #638 tree')
    m = t.m
    h, k, title = parallel.model.PLAN['arms'][arm]
    require('guard_rho' not in vars(m) and
            (m.pickup_r, m.flex_k, m.title_excluded) == (h*m.e*(1.-m.late), k*m.u, title),
            'Install the full both arm in the caller first')
    equation, residual = t.equations, t.residual
    require(residual.__module__ == __name__ and residual.__qualname__ == 'terminal.<locals>.terminal_residual'
            and getattr(equation, '__func__', None) is live_credit.equations,
            'Install terminal(t) with the original dynamic equations first')
    tree = parallel.live_tree.Tree
    require('eliminate' not in vars(t) and 'block' not in vars(t)
            and type(t).eliminate is tree.eliminate and type(t).block is tree.block,
            'Use the canonical Schur block including the new terminal row')
    signature = parallel._signature(t)
    original = t.block
    counts = dict(workers=workers, shared_bytes=0, updates=0, parity_blocks=0)
    arena, borrowed = None, ()
    with ExitStack() as stack:
        stack.enter_context(parallel._single_thread())

        def eliminate(x, v):
            nonlocal arena, borrowed
            require(t.equations is equation and t.residual is residual and t.block == original,
                    'Same terminal and dynamic equations throughout elimination')
            require(not any(r() is not None for r in borrowed), 'Previous Schur step is still in use')
            parallel._layout(t, x, v)
            if arena is None:
                arena = stack.enter_context(parallel._arena(t, parallel.DEPTH, workers, _initialize,
                                                            (Path(base), arm, signature)))
                counts['shared_bytes'] = arena[2]
            pool, blocks, _ = arena
            with np.errstate(all='raise', under='ignore'):
                result = parallel.deep.backward(pool, t, blocks, x, v)
                if counts['updates'] == 0:
                    counts['parity_blocks'] = parallel._parity(t, blocks, parallel.DEPTH, original)
            step = [(g.view(), H.view()) for g, H in result]
            for pair in step:
                for a in pair:
                    a.setflags(write=False)
            borrowed = tuple(ref(a) for pair in step for a in pair)
            counts['updates'] += 1
            return step

        t.eliminate = eliminate
        try:
            yield counts
        finally:
            del t.eliminate
