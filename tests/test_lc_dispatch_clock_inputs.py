"""Synthetic receipts and small broadcast trees for the #643 input stream."""

from contextlib import contextmanager, ExitStack
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.lc_evidence import dispatch_clock_inputs as clock


BASE, ROOT = Path('synthetic-base'), Path('synthetic-root')
RULE = 'i1_near'
OLD_SHA = '7'*64


def checksum(path):
    return hashlib.sha256(str(path).encode()).hexdigest()


def arrays(state):
    x = [np.broadcast_to(state,(8**j,27)) for j in range(5)]
    v = [np.broadcast_to(np.zeros(32),(8**j,32)) for j in range(5)]
    return x,v


class ClockInputTests(unittest.TestCase):
    def setUp(self):
        self.opening_state = object()
        self.t = SimpleNamespace(lam=1., m=SimpleNamespace(eps=clock.SIGNS,prob=np.full(16,1./16)),
                                 prob=np.full(8,1./8), s=self.opening_state)
        self.origin = object()
        self.source = Mock(side_effect=self.source_pair)
        self.replay = Mock(side_effect=self.both_pair)
        self.prepare = Mock(return_value=(self.t,self.source,self.origin))
        self.lanes = Mock(side_effect=self.lane)
        with ExitStack() as stack:
            for obj,name,replacement in (
                (clock.receipts,'_root',lambda x:x), (clock.receipts,'lane',self.lanes),
                (clock.solver,'prepare',self.prepare), (clock.solver,'replay',self.replay),
                (clock,'digest',checksum), (clock,'read',self.read),
                (clock.market.model,'installed',self.install), (clock.market.model,'opening',self.opening),
            ):
                stack.enter_context(patch.object(obj,name,replacement))
            self.addCleanup(stack.pop_all().close)

    def read(self,path):
        if path == clock.REG:
            return dict(id=643,source=[571,607,608,641,642])
        self.assertEqual(path.name,'review.json')
        return dict(index=checksum(path.parent/'index.json'),edition='B',passed=44)

    def lane(self,root,arm,rule,i,origin):
        self.assertEqual((root,arm,rule,origin),(ROOT/'runs607','both',RULE,self.origin))
        folder = root / arm / rule / f'lane{i}'
        return {(d,k):checksum(folder/d/f'pair{k}'/'audit.json') for d,k in clock.solver.lag.pairs(i)}

    def state(self,sign):
        state = np.zeros(27)
        state[3],state[18] = sign,2.
        return state

    def source_pair(self,day,k):
        month,horizon = clock.market.market.opening(day)
        key = dict(day=day,sign=2*k+1,month=month,layer=horizon-1,cover=2.,ratio=1.,delta=[0.,0.])
        state = self.state(key['sign'])
        self.t.s = state
        return key,*arrays(state),OLD_SHA

    @contextmanager
    def install(self,t,arm):
        self.assertEqual(arm,'both')
        self.assertFalse(hasattr(t.m,'pickup_r'))
        t.m.pickup_r = .5
        try:
            yield
        finally:
            del t.m.pickup_r

    @staticmethod
    def opening(m,state):
        x = state.copy()
        x[18] -= m.pickup_r
        return x

    def both_pair(self,t,folder,arm,key,sha,verify):
        k = key['sign']//2
        self.assertIs(t,self.t)
        self.assertEqual((arm,sha,verify),('both',OLD_SHA,False))
        self.assertEqual(folder,ROOT/'runs607'/'both'/RULE/f'lane{k%4}'/key['day']/f'pair{k}')
        checks = [dict(sign=j,branches=9360,passed=True,bad={},failed={}) for j in (2*k+1,2*k)]
        row = dict(arm=arm,source=sha,passed=True,steps=[dict(label='direct',checks=checks)])
        state = self.state(key['sign'])
        state[18] -= .5
        return row,arrays(state)

    def test_stream_yields_all_pairs_chronologically_with_one_preparation(self):
        result = []
        for day,k,j,t,identity,both in clock.generate(BASE,ROOT,RULE):
            self.assertIs(t.s,self.opening_state)
            self.assertFalse(hasattr(t.m,'pickup_r'))
            self.assertEqual((identity[0][0][0,3],both[0][0][0,18]),(2*k+1,1.5))
            result.append((day,k,j))
        self.assertEqual(result,[(d,k,clock.market.market.opening(d)[1]-1) for d in clock.market.DATES for k in range(8)])
        self.prepare.assert_called_once_with(BASE,RULE,'B')
        self.assertEqual((self.lanes.call_count,self.source.call_count,self.replay.call_count),(4,176,176))

    def test_missing_lane_member_rejects_before_loading_any_tree(self):
        def omitted(*args):
            roster = self.lane(*args)
            roster.popitem()
            return roster
        self.lanes.side_effect = omitted
        with self.assertRaisesRegex(ValueError,'lane order and membership'):
            next(clock.generate(BASE,ROOT,RULE))
        self.source.assert_not_called()
        self.replay.assert_not_called()

    def test_rejected_lane_review_does_not_yield_partial_results(self):
        def reject_review(path):
            row = self.read(path)
            if path.name == 'review.json':
                row['passed'] -= 1
            return row
        with patch.object(clock,'read',reject_review), self.assertRaisesRegex(ValueError,'entire #607'):
            next(clock.generate(BASE,ROOT,RULE))
        self.source.assert_not_called()

    def test_wrong_source_or_missing_negative_sign_fails_and_restores_start(self):
        for wrong in ('source','sign'):
            def tamper(*args):
                row,tree = self.both_pair(*args)
                if wrong == 'source':
                    row['source'] = '8'*64
                else:
                    row['steps'][0]['checks'][1]['sign'] = row['steps'][0]['checks'][0]['sign']
                return row,tree
            self.replay.side_effect = tamper
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError,'full step|both original signs'):
                next(clock.generate(BASE,ROOT,RULE))
            self.assertIs(self.t.s,self.opening_state)

    def test_wrong_opening_node_is_rejected(self):
        def tamper(*args):
            row,tree = self.both_pair(*args)
            tree[0][0] = tree[0][0].copy()
            tree[0][0][0,18] += .1
            return row,tree
        self.replay.side_effect = tamper
        with self.assertRaises(AssertionError):
            next(clock.generate(BASE,ROOT,RULE))
        self.assertIs(self.t.s,self.opening_state)
        self.assertFalse(hasattr(self.t.m,'pickup_r'))


if __name__ == '__main__':
    unittest.main()
