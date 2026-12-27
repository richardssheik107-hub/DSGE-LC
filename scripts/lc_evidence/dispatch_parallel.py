"""#627. Shared memory for the existing depth-six Schur elimination."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from ctypes import CDLL, c_int
from multiprocessing import get_context, shared_memory
from multiprocessing.util import Finalize
import os
from pathlib import Path
from weakref import ref

import numpy as np

from . import dispatch_model as model, delivery_leaf_check as speed
from . import live_arrival, live_deep as deep, live_tree
from .record import require


FILES = list(dict.fromkeys([*model.FILES, *speed.FILES, *live_arrival.FILES, *deep.FILES,
                            Path(live_tree.__file__).resolve(), Path(__file__).resolve()]))
DEPTH = 6
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def _openblas():
    """The NumPy wheel may already have loaded its Windows BLAS in the caller."""
    for path in (Path(np.__file__).resolve().parents[1] / 'numpy.libs').glob('*openblas*.dll'):
        lib = CDLL(str(path))
        for prefix, suffix in (('scipy_', '64_'), ('scipy_', ''), ('', '64_'), ('', '')):
            get = getattr(lib, f'{prefix}openblas_get_num_threads{suffix}', None)
            set_threads = getattr(lib, f'{prefix}openblas_set_num_threads{suffix}', None)
            if get and set_threads:
                get.restype = c_int
                set_threads.argtypes = [c_int]
                set_threads.restype = None
                return get, set_threads
    return None


@contextmanager
def _single_thread():
    previous = {key: os.environ.get(key) for key in THREADS}
    blas = _openblas()
    if blas is None:
        require(all(previous[k] == '1' for k in THREADS[:3]),
                'Start Python with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS set to 1')
    with ExitStack() as stack:
        if blas is not None:
            get, set_threads = blas
            stack.callback(set_threads, get())
            set_threads(1)
            require(get() == 1, 'Could not limit the main NumPy BLAS to one thread')
        try:
            os.environ.update(dict.fromkeys(THREADS, '1'))
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _signature(t):
    m = t.m
    arrays = (t.h, t.policy, t.center, t.prob, m.prob, m.eps, m.positive_anchor, m.scale)
    return (t.artifact, t.ix, t.id, t.mode, t.closure, t.ns, t.nu, t.lam, t.extra, t.volume, t.unit,
            t.consumption, m.pickup_r, m.flex_k, m.title_excluded, m.primitive, m.p,
            t.equations.__qualname__, t.residual.__qualname__, t.unconstrained.__qualname__,
            tuple((a.shape, a.dtype.str, a.tobytes()) for a in map(np.asarray, arrays)))


def _detach(area):
    deep.BLOCKS.clear()
    area.close()


def _initialize(base, arm, signature, depth, name):
    # #480 constructs this exact tree before any dated opening or signed controls
    # are loaded. A worker only evaluates explicit x/v blocks from shared memory.
    t = live_arrival.system(base.parent, 1, 'near', 'A')
    with ExitStack() as opening:
        opening.enter_context(model.installed(t, arm))
        require(_signature(t) == signature, 'Worker must reconstruct the same dispatch equations')
        opening.enter_context(speed.accelerated(t))
        area = shared_memory.SharedMemory(name=name, create=False)
        deep.BLOCKS = {}
        opening.callback(_detach, area)
        deep.WORK, deep.AREA = t, area
        deep.BLOCKS = deep.access(area, deep.layout(t, depth)[1])
        Finalize(None, opening.pop_all().close, exitpriority=10)


@contextmanager
def _arena(t, depth, workers, initializer, args):
    size, dims = deep.layout(t, depth)
    handle = shared_memory.SharedMemory(create=True, size=size)
    try:
        blocks = deep.access(handle, dims)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                                 initializer=initializer, initargs=(*args, depth, handle.name)) as pool:
            yield pool, blocks, size
    finally:
        try:
            handle.close()
        finally:
            handle.unlink()


def _parity(t, blocks, depth, original):
    checked = 0
    for j in range(depth, -1, -1):
        n = 8**j
        chunk = 84 if j == depth else 10
        # The last sample also checks the partial block at each layer boundary.
        starts = (0,) if n <= chunk else (0, ((n - 1) // chunk) * chunk)
        for lo in starts:
            hi = min(lo + chunk, n)
            child = None
            if j < depth:
                child = [blocks[j + 1, k][8*lo:8*hi].reshape(hi-lo, 8, *blocks[j + 1, k].shape[1:])
                         for k in ('v', 'g', 'H')]
            canonical = original(blocks[j, 'x'][lo:hi], blocks[j, 'v'][lo:hi], child)
            speed.same(tuple(blocks[j, k][lo:hi] for k in ('g', 'H')), canonical)
            checked += 1
    return checked


def _layout(t, x, v):
    require(len(x) == len(v) == DEPTH + 1, 'Parallel elimination requires a full six-step tree')
    for j, (a, b) in enumerate(zip(x, v, strict=True)):
        require(all(q.shape == (8**j, n) and q.dtype == np.float64 and np.isfinite(q).all()
                    for q, n in ((a, t.ns), (b, t.nu))), 'Complete finite float64 Schur layers')


@contextmanager
def installed(t, base, arm, workers):
    """Use one arena for consecutive t.correct calls under the same installed arm.

    Only eliminate is replaced. Its borrowed Schur views are for the current
    line search and must be released before another update or context exit.
    """
    require(type(workers) is int and 1 <= workers <= 8, 'One to eight Schur workers')
    require((t.ix, t.mode, t.closure, t.ns, t.nu) == (1, 'near', 'worker', 27, 32)
            and not t.extra and t.lam == 1. and arm in ('identity', 'both'), 'Registered #627 tree')
    m = t.m
    h, k, title = model.PLAN['arms'][arm] if arm != 'identity' else (0., 0., 0.)
    require('guard_rho' not in vars(m) and
            (m.pickup_r, m.flex_k, m.title_excluded) == (h*m.e*(1.-m.late), k*m.u, title),
            'Install the same full dispatch arm in the caller first')
    require('eliminate' not in vars(t) and type(t).eliminate is live_tree.Tree.eliminate
            and type(t).block is live_tree.Tree.block, 'Canonical elimination and blocks')
    signature = _signature(t)
    original = live_tree.Tree.block.__get__(t)
    counts = dict(workers=workers, shared_bytes=0, updates=0, parity_blocks=0)
    arena, borrowed = None, ()
    with ExitStack() as stack:
        stack.enter_context(_single_thread())

        def eliminate(x, v):
            nonlocal arena, borrowed
            require(not any(r() is not None for r in borrowed), 'Previous Schur step is still in use')
            _layout(t, x, v)
            if arena is None:
                arena = stack.enter_context(_arena(t, DEPTH, workers, _initialize,
                                                   (Path(base), arm, signature)))
                counts['shared_bytes'] = arena[2]
            pool, blocks, _ = arena
            with np.errstate(all='raise', under='ignore'):
                result = deep.backward(pool, t, blocks, x, v)
                if counts['updates'] == 0:
                    counts['parity_blocks'] = _parity(t, blocks, DEPTH, original)
            # Fresh views track this step's lifetime without another copy of H.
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
