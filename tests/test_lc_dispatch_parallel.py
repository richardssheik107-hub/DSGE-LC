from contextlib import contextmanager, nullcontext
from multiprocessing import shared_memory
from multiprocessing.util import Finalize
from pathlib import Path
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_parallel as parallel


class Toy:
    ns, nu = 2, 1

    def block(self, x, v, child):
        if not all(os.environ[k] == '1' for k in parallel.THREADS):
            raise RuntimeError('Toy Schur needs one thread')
        g = x[:, :1] + v
        H = x[:, None, :] + v[:, :, None]
        if child is not None:
            cv, cg, cH = child
            g = g + (cv + cg).sum(1)
            H = H + cH.sum(1)
        return g, H


def initialize_toy(depth, name):
    deep = parallel.deep
    deep.WORK = Toy()
    area = shared_memory.SharedMemory(name=name)
    deep.BLOCKS = deep.access(area, deep.layout(deep.WORK, depth)[1])
    Finalize(None, parallel._detach, args=(area,), exitpriority=10)


def inputs(t, depth):
    x = [np.arange(8**j*t.ns, dtype=float).reshape(8**j, t.ns) / 3. for j in range(depth + 1)]
    v = [np.arange(8**j*t.nu, dtype=float).reshape(8**j, t.nu) / 13. for j in range(depth + 1)]
    return x, v


class ParallelTests(unittest.TestCase):
    def test_spawned_partition_matches_canonical_and_detects_bad_derivative(self):
        t = Toy()
        depth = 3
        x, v = inputs(t, depth)
        deep = parallel.deep
        before = {k: os.environ.get(k) for k in parallel.THREADS}
        with parallel._single_thread():
            expected = parallel.live_tree.Tree.eliminate(t, x, v)
            with parallel._arena(t, depth, 2, initialize_toy, ()) as (pool, blocks, size):
                self.assertEqual(size, deep.layout(t, depth)[0])
                checked = deep.backward(pool, t, blocks, x, v)
                for given, wanted in zip(checked, expected, strict=True):
                    parallel.speed.same(given, wanted)
                self.assertEqual(parallel._parity(t, blocks, depth, t.block), 6)
                blocks[depth, 'H'][-1, 0, 0] += 1.
                with self.assertRaisesRegex(ValueError, 'Mismatch'):
                    parallel._parity(t, blocks, depth, t.block)
                del checked
        self.assertEqual(before, {k: os.environ.get(k) for k in parallel.THREADS})

    def test_reuse_borrowed_steps_and_restore_on_failure(self):
        tree = object.__new__(parallel.live_tree.Tree)
        tree.ix, tree.mode, tree.closure, tree.ns, tree.nu = 1, 'near', 'worker', 27, 32
        tree.extra, tree.lam = False, 1.
        tree.m = SimpleNamespace(e=.25, late=.25, u=1., pickup_r=0., flex_k=0., title_excluded=0.)
        x, v = inputs(tree, 1)
        opens, closes = [], []
        storage = [(np.zeros_like(b), np.zeros((len(b), tree.nu, tree.ns))) for b in v]

        @contextmanager
        def arena(*args):
            opens.append(args)
            try:
                yield None, {}, 1000
            finally:
                closes.append(True)

        class Stop(Exception):
            pass

        with (patch.object(parallel, 'DEPTH', 1), patch.object(parallel, '_signature', return_value=()),
              patch.object(parallel, '_single_thread', side_effect=nullcontext),
              patch.object(parallel, '_arena', side_effect=arena),
              patch.object(parallel.deep, 'backward', side_effect=[storage, storage, Stop('worker')]),
              patch.object(parallel, '_parity', return_value=2) as parity):
            with self.assertRaisesRegex(Stop, 'worker'):
                with parallel.installed(tree, Path('.'), 'identity', 2) as counts:
                    self.assertEqual(opens, [])
                    step = tree.eliminate(x, v)
                    self.assertTrue(np.shares_memory(step[0][1], storage[0][1]))
                    self.assertFalse(step[0][1].flags.writeable)
                    with self.assertRaisesRegex(ValueError, 'still in use'):
                        tree.eliminate(x, v)
                    del step
                    tree.eliminate(x, v)
                    self.assertEqual(counts, dict(workers=2, shared_bytes=1000, updates=2, parity_blocks=2))
                    tree.eliminate(x, v)
        self.assertEqual((len(opens), len(closes), parity.call_count), (1, 1, 1))
        self.assertNotIn('eliminate', vars(tree))
