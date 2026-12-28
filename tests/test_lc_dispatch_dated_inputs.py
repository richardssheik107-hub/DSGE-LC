"""Synthetic #699 inputs, including a delayed target and separate plan/calendar ratios."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_dated_inputs as job


BASE, ROOT = Path('synthetic571'), Path('synthetic607')


class DatedInputs(TestCase):
    def setUp(self):
        self.fault = None
        self.calls = []
        self.initial = object()
        class Model(SimpleNamespace):
            recover = conditions = None
        m = Model(c0=SimpleNamespace(q=2.), e=.25, late=.25, tau=.5, loss=.99,
                  carry=True, storage=True, ns=27, nu=26, u=1.)
        self.t = SimpleNamespace(s=self.initial, m=m, clock=m, lam=1., nu=32,
                                 allocation=lambda x, v: dict(q=v[:, 0], planned=v[:, 1]))
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(job.source, 'generate', self.generate))
        stack.enter_context(patch.object(job.solver.screen.old, 'root', self.opening))
        stack.enter_context(patch.object(job.receipts, '_receipt', self.receipt))
        stack.enter_context(patch.object(job.solver.lag.prev, 'load', side_effect=AssertionError('NPZ reload')))

    @staticmethod
    def opening(t, cover, sign, ratio, delta):
        x = np.zeros(27)
        x[0], x[1], x[3] = *delta, sign
        x[5] = x[19] = 1.
        x[17], x[18] = ratio*t.m.c0.q, cover*t.m.c0.q-.25/.99
        return x

    def generate(self, base, root, rule, edition, lane, parts):
        self.assertEqual((base, root, rule), (BASE, ROOT, 'i1_near'))
        self.calls.append((edition, lane, parts))
        for d in job.DAYS:
            month, h = job.source.market.market.opening(d)
            j = h-1
            for k in range(lane, 8, parts):
                if self.fault == 'missing':
                    return
                key = dict(id=571, ix=1, mode='near', month=month, day=d, layer=j,
                           ratio=1.125, sign=2*k+1, cover=2., delta=[.01, -.02], origin='prior')
                sha = sha256(f'{d}/{k}'.encode()).hexdigest()
                seal = dict(id=607, arm='both', rule=rule, pair=k, day=d, sign=2*k+1,
                            month=month, layer=j, source=sha)
                self.pending = key, seal
                x = self.opening(self.t, 2., 2*k+1, 1.125, key['delta'])
                x[18] -= .09375
                X = [x[None]]
                V = []
                for i in range(5):
                    v = np.zeros((8**i, 32)) if i < j else np.broadcast_to(np.zeros(32), (8**i, 32))
                    if i < j:
                        v[:, 0] = 3.+i
                        v[:, 1] = 4.+i+np.arange(len(v))/10.
                        child = np.zeros((8**(i+1), 27))
                        child[:, [4, 17]] = np.repeat(v[:, :2], 8, axis=0)
                        X.append(child)
                    elif i < 4:
                        X.append(np.broadcast_to(np.zeros(27), (8**(i+1), 27)))
                    V.append(v)
                if self.fault == 'root':
                    X[0][0, 17] += .1
                if self.fault == 'inheritance' and j == 2:
                    X[j][-1, 17] = X[j][0, 17]
                yield d, k, j, self.t, (X, V), seal

    def receipt(self, path):
        key, seal = self.pending
        k = seal['pair']
        expected = BASE/'前期载荷571'/'i1_near'/f'lane{k%4}'/key['day']/f'pair{k}'/'audit.json'
        self.assertEqual(path, expected)
        if self.fault == 'date':
            key = dict(key, day='1999-11')
        return dict(key=key, passed=self.fault != 'failed'), ('f'*64 if self.fault == 'sha' else seal['source'])

    def test_separate_ratios_and_all_original_addresses(self):
        for edition, parts in (('A', 1), ('B', 4)):
            seen = set()
            for lane in range(parts):
                for day, k, j, t, (X, _), seal, ratio, key in job.stream(BASE, ROOT, edition, lane, parts):
                    self.assertIs(t.s, self.initial)
                    self.assertNotIn('pickup_r', vars(t.m))
                    self.assertIs(key, self.pending[0])
                    self.assertIs(seal, self.pending[1])
                    self.assertEqual((key['ratio'], key['layer'], key['sign']), (1.125, j, 2*k+1))
                    self.assertEqual(ratio, job._ratio(day))
                    self.assertNotEqual(X[j][0, 17], X[0][0, 17])
                    self.assertEqual(k % parts, lane)
                    seen.add((day, k))
            self.assertEqual(seen, {(d, k) for d in job.DAYS for k in range(8)})
        self.assertEqual(self.calls, [('A', 0, 1), *(('B', i, 4) for i in range(4))])

    def test_leap_and_natural_previous_month(self):
        for day, value in (('2024-02', 29/31), ('2024-03', 31/29), ('2025-03', 31/28),
                           ('2026-01', 31/31), ('2026-04', 30/31)):
            self.assertEqual(job._ratio(day), value)

    def test_reject_tampered_key_or_plan_and_incomplete_stream(self):
        for self.fault in ('missing', 'sha', 'failed', 'date', 'root', 'inheritance'):
            with self.subTest(fault=self.fault), self.assertRaises((AssertionError, ValueError)):
                list(job.stream(BASE, ROOT, 'B', 7, 8))
            self.assertIs(self.t.s, self.initial)
            self.assertNotIn('pickup_r', vars(self.t.m))
