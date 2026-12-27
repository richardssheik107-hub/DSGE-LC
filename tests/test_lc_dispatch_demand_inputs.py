"""Synthetic #641 manifests and on-demand tree loading without numerical replay."""

from contextlib import ExitStack
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.lc_evidence import dispatch_demand_inputs as demand


BASE = Path('synthetic-base')
ROOT = Path('synthetic-run')
ORIGIN = [dict(index='a'*64, review='b'*64) for _ in range(4)]
STAMP = {'demo.py':'c'*64}


def sha(path):
    return hashlib.sha256(str(path).encode()).hexdigest()


def checks(pair, branches):
    return [dict(sign=j, branches=branches, passed=True, limit=0.) for j in (2*pair+1,2*pair)]


class DemandInputsTests(unittest.TestCase):
    def setUp(self):
        self.files, self.old, self.candidates = {},{},{}
        all_days = demand.market.DATES
        early = set(all_days[:5]) | {d for d in all_days if demand.market.market.opening(d)[1] == 3}
        self.flags = {day:day in early for day in all_days}
        self.days = sorted(early | {all_days[-1]})
        self.t = SimpleNamespace(s=object(), m=SimpleNamespace(e=.25,late=.25))
        self.opening_object = self.t.s
        for num,day in enumerate(all_days,1):
            for k in range(8):
                month,j = demand.market.market.opening(day)
                tag = BASE/'前期载荷571'/demand.RULE/f'lane{k%4}'/day/f'pair{k}'/'audit.json'
                self.files[tag] = dict(passed=True,key=dict(id=571,day=day,sign=2*k+1,month=month,
                    layer=j-1,cover=float(num),ratio=1.01,delta=[0.,0.]))
                self.old[day,k] = sha(tag)
        pref = ROOT/'runs607'/'both'/demand.RULE
        for lane in range(4):
            folder = pref/f'lane{lane}'
            entries = []
            for day,k in demand.solver.lag.pairs(lane):
                tag = folder/day/f'pair{k}'/'audit.json'
                self.files[tag] = dict(arm='both',passed=True,source=self.old[day,k],steps=[
                    dict(label='direct',checks=checks(k,9360))])
                entries.append(dict(day=day,pair=k,passed=True,sha=sha(tag)))
            reg = dict(id=607,arm='both',rule=demand.RULE,lane=lane,origin=ORIGIN,sha256_lf=STAMP)
            self.files[folder/'registration.json'] = reg
            self.files[folder/'index.json'] = dict(reg,entries=entries)
            self.files[folder/'review.json'] = dict(index=sha(folder/'index.json'),edition='B',passed=44)
        summary = dict(id=613, sha256_lf=STAMP, summary={}, receipts={})
        for arm in demand.ARMS:
            summary['summary'][arm] = dict(attempts=56,passed=56,exceptions=0,accepted_edges=56*149792)
            for k in range(8):
                folder = ROOT/'runs613full'/arm/f'pair{k}'
                entries = []
                for day in self.days:
                    tag = folder/day/'audit.json'
                    candidate = folder/day/'candidate.npz'
                    source = (sha(pref/f'lane{k%4}'/day/f'pair{k}'/'audit.json')
                              if arm=='both' else self.old[day,k])
                    layer = demand.market.market.opening(day)[1]-1
                    self.files[tag] = dict(passed=True,day=day,sign=2*k+1,layer=layer,source=source,
                        sha=sha(candidate),checks=checks(k,74896),trace=[dict(limit=0.)],
                        delayed=dict(mean=[1.,2.,3.,4.],min_shadow_slack=.5))
                    entries.append(dict(day=day,passed=True,sha=sha(tag)))
                    key = self.files[BASE/'前期载荷571'/demand.RULE/f'lane{k%4}'/day/f'pair{k}'/'audit.json']['key']
                    state = self.opening(self.t,key['cover'],key['sign'],key['ratio'],key['delta'])
                    if arm == 'both':
                        state[18] -= demand.solver.PLAN['arms']['both'][0]*.25*.75*40.
                    self.candidates[candidate] = state
                reg = dict(id=613,arm=arm,pair=k,origin=ORIGIN,sha256_lf=STAMP)
                self.files[folder/'registration.json'] = reg
                self.files[folder/'index.json'] = dict(reg,entries=entries)
                self.files[folder/'review.json'] = dict(index=sha(folder/'index.json'),edition='B',passed=7)
                summary['receipts'][arm+str(k)] = sha(folder/'review.json')
        self.files[ROOT/'depth_review.json'] = summary
        self.forbidden = Mock(side_effect=AssertionError('Historical tree callback must not be called'))
        self.prepare = Mock(return_value=(self.t,self.forbidden,ORIGIN))
        self.loader = Mock(side_effect=self.load)
        with ExitStack() as exit_stack:
            for obj,name,replacement in (
                (demand.archive,'_root',lambda p:p), (demand.archive,'_members',Mock()),
                (demand.archive,'_receipt',self.packet), (demand.archive,'_origin',Mock(return_value=(ORIGIN,self.old))),
                (demand.archive,'_path',Mock()), (demand.archive,'_identity',lambda p:(1,)),
                (demand,'fingerprints',lambda f:STAMP), (demand.solver,'prepare',self.prepare),
                (demand.solver.screen.old,'root',self.opening), (demand.d5,'read_tree',self.loader),
                (demand.market.timing,'private_flags',lambda p:self.flags),
            ):
                exit_stack.enter_context(patch.object(obj,name,replacement))
            self.addCleanup(exit_stack.pop_all().close)

    def packet(self, path):
        return self.files[path],sha(path)

    def opening(self,t,cover,sign,ratio,delta):
        state = np.zeros(27)
        state[3],state[5],state[18],state[19] = sign,40.,100.+cover,40.
        return state

    def load(self,path,checksum):
        self.assertEqual(checksum,sha(path))
        return [self.candidates[path][None]], [object()]

    def test_one_prepare_and_one_requested_tree_no_install_or_four_step_load(self):
        t,days,get = demand.signed(BASE,ROOT)
        self.assertIs(t,self.t)
        self.assertEqual(days,self.days)
        self.prepare.assert_called_once_with(BASE,demand.RULE,'B')
        self.forbidden.assert_not_called()
        self.loader.assert_not_called()
        t.m.pickup_r = 123.
        x,v,layer,mean = get('both',3,days[2])
        self.loader.assert_called_once_with(ROOT/'runs613full'/'both'/'pair3'/days[2]/'candidate.npz',
                                            sha(ROOT/'runs613full'/'both'/'pair3'/days[2]/'candidate.npz'))
        self.assertEqual((x[0][0,3],layer,mean),(7.,demand.market.market.opening(days[2])[1]-1,[1.,2.,3.,4.]))
        self.assertEqual(len(v),1)
        self.assertIs(t.s,self.opening_object)
        self.assertEqual(t.m.pickup_r,123.)
        with self.assertRaisesRegex(ValueError, 'eligible'):
            get('identity',False,days[0])

    def test_missing_signed_date_and_rejected_sign_fail_before_tree_access(self):
        folder = ROOT/'runs613full'/'identity'/'pair0'
        entries = self.files[folder/'index.json']['entries']
        removed = entries.pop()
        with self.assertRaisesRegex(ValueError, 'registration, index and B review'):
            demand.signed(BASE,ROOT)
        entries.append(removed)
        self.files[folder/self.days[0]/'audit.json']['checks'][1]['passed'] = False
        with self.assertRaisesRegex(ValueError, 'Both original signed cases'):
            demand.signed(BASE,ROOT)
        self.loader.assert_not_called()

    def test_wrong_warm_parent_rejected_even_with_valid_signed_candidate(self):
        tag = ROOT/'runs613full'/'both'/'pair2'/self.days[0]/'audit.json'
        self.files[tag]['source'] = self.old[self.days[0],2]
        with self.assertRaisesRegex(ValueError, 'warm parent and verdict'):
            demand.signed(BASE,ROOT)
        self.loader.assert_not_called()

    def test_wrong_opening_rejected_only_when_the_candidate_is_requested(self):
        _,days,get = demand.signed(BASE,ROOT)
        self.candidates[ROOT/'runs613full'/'identity'/'pair0'/days[0]/'candidate.npz'][18] += .001
        self.loader.assert_not_called()
        with self.assertRaises(AssertionError):
            get('identity',0,days[0])
        self.loader.assert_called_once()


if __name__ == '__main__':
    unittest.main()
