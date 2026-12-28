"""Synthetic #659 opening ancestry, sign twins and lane partition checks."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_inputs as job


BASE, ROOT = Path('synthetic571'), Path('synthetic659')


def digest(path):
    return hashlib.sha256(str(path).encode()).hexdigest()


def tree(state):
    return tuple([np.broadcast_to(a, (8**i, len(a))) for i in range(5)]
                 for a in (state, np.zeros(32)))


class Inputs(unittest.TestCase):
    def setUp(self):
        self.before = object()
        self.t = SimpleNamespace(s=self.before, lam=1., prob=np.full(8, .125),
                                 m=SimpleNamespace(eps=job.clock.SIGNS, prob=np.full(16, .0625)))
        self.calls, self.editions = [], []
        self.fault = ''
        with ExitStack() as stack:
            for obj, name, value in (
                (job.receipts, '_root', lambda p: p), (job.receipts, 'lane', self.lane),
                (job.receipts, '_receipt', lambda p: ({}, digest(p))),
                (job.solver, 'prepare', self.prepare), (job.solver, 'replay', self.replay),
                (job, 'digest', digest), (job.clock, 'digest', digest),
                (job.clock, 'read', self.review), (job.market.model, 'installed', self.installed),
                (job.market.model, 'opening', self.opening),
            ):
                stack.enter_context(patch.object(obj, name, value))
            self.addCleanup(stack.pop_all().close)

    def prepare(self, base, rule, edition):
        self.assertEqual((base, rule), (BASE, 'i1_near'))
        self.editions.append(edition)
        return self.t, self.source, 'old'

    def lane(self, directory, arm, rule, i, origin):
        self.assertEqual((directory, arm, rule, origin), (ROOT/'runs607', 'both', 'i1_near', 'old'))
        folder = directory/arm/rule/f'lane{i}'
        data = {(d, k): digest(folder/d/f'pair{k}'/'audit.json') for d, k in job.solver.lag.pairs(i)}
        if i == 3 and self.fault == 'omitted':
            data.popitem()
        return data

    def review(self, path):
        return dict(index=digest(path.parent/'index.json'), edition='B',
                    passed=43 if self.fault == 'partial' else 44)

    def source(self, d, k):
        self.assertIs(self.t.s, self.before)
        month, horizon = job.market.market.opening(d)
        key = dict(day=d, sign=2*k+1, month=month, layer=horizon-1, cover=2., ratio=1.,
                   delta=[0., float(k == 5 and self.fault == 'opening')])
        state = np.zeros(27)
        state[3], state[18] = key['sign'], 2.
        self.t.s = state
        return key, *tree(state), digest((d, k))

    @contextmanager
    def installed(self, t, arm):
        self.assertEqual(arm, 'both')
        self.assertNotIn('pickup_r', vars(t.m))
        t.m.pickup_r = .09375
        try:
            yield
        finally:
            del t.m.pickup_r

    @staticmethod
    def opening(m, state):
        state = state.copy()
        state[18] -= m.pickup_r
        return state

    def replay(self, t, folder, arm, key, sha, verify):
        d, k = key['day'], key['sign']//2
        self.calls.append((d, k))
        self.assertEqual((arm, sha, verify), ('both', digest((d, k)), False))
        self.assertEqual(folder, ROOT/'runs607'/'both'/'i1_near'/f'lane{k%4}'/d/f'pair{k}')
        checks = [dict(sign=s, branches=9360, passed=True, bad={}, failed={}) for s in (2*k+1, 2*k)]
        if self.fault == 'branches':
            checks[1]['branches'] -= 1
        label = 'retry' if k % 2 else 'direct'
        last = dict(label=label, sha=digest(folder/(label+'.npz')), checks=checks)
        row = dict(arm=arm, source=sha, passed=True, steps=[last])
        if self.fault == 'ancestry':
            row['source'] = '0'*64
        state = t.s.copy()
        if self.fault != 'root':
            state[18] -= .09375
        return row, tree(state)

    def stream(self, edition='A', lane=0, parts=1, rule='i1_near'):
        return job.generate(BASE, ROOT, rule, edition, lane, parts)

    def test_complete_AB_identical_seals_for_each_partition(self):
        canonical = {}
        for parts in (1, 2, 4, 8):
            collected = {}
            for lane in range(parts):
                edition = 'A' if parts == 1 else 'B'
                self.calls.clear()
                expected = [(d, k) for d in job.market.DATES for k in range(lane, 8, parts)]
                for d, k, j, t, (x, v), seal in self.stream(edition, lane, parts):
                    self.assertIs(t.s, self.before)
                    self.assertNotIn('pickup_r', vars(t.m))
                    self.assertEqual((j, x[0][0, 3], len(v)), (seal['layer'], 2*k+1, 5))
                    self.assertEqual(seal['step'], 'retry' if k % 2 else 'direct')
                    self.assertEqual(seal, json.loads(json.dumps(seal, allow_nan=False)))
                    self.assertNotIn((d, k), collected)
                    collected[d, k] = seal
                self.assertEqual(self.calls, expected)
                self.assertEqual(self.editions[-1], edition)
            self.assertEqual(len(collected), 176)
            self.assertEqual(sum(v['layer'] == 2 for v in collected.values()), 8)
            if parts == 1:
                canonical = collected
            self.assertEqual(collected, canonical)

    def test_incomplete_external_lane_blocks_first_yield(self):
        for self.fault in ('omitted', 'partial'):
            with self.subTest(fault=self.fault), self.assertRaises(ValueError):
                next(self.stream('A', 0, 8))
            self.assertEqual(self.calls, [])

    def test_changed_lane_seal_blocks_first_yield(self):
        with patch.object(job, '_lanes', side_effect=[['before'], ['changed']]), \
                self.assertRaisesRegex(ValueError, 'Stable #607'):
            next(self.stream())
        self.assertEqual(self.calls, [])

    def test_cross_partition_opening_original_sign_and_state_restoration(self):
        for self.fault in ('opening', 'branches', 'ancestry', 'root'):
            error = AssertionError if self.fault == 'root' else ValueError
            with self.subTest(fault=self.fault), self.assertRaises(error):
                next(self.stream('B', 5, 8))
            self.assertIs(self.t.s, self.before)
            self.assertNotIn('pickup_r', vars(self.t.m))

    def test_invalid_request_cannot_start_a_replay(self):
        for options in (dict(edition='Z'), dict(rule='i1_free'), dict(parts=3),
                        dict(lane=-1), dict(lane=True), dict(lane=2, parts=2), dict(parts=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                next(self.stream(**options))
        self.assertEqual(self.editions, [])
