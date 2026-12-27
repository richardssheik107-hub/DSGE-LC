"""Synthetic sibling-support checks without loading or solving any archived tree."""

from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_twin_census as twins


class TwinCensusTest(unittest.TestCase):
    def setUp(self):
        self.scale, self.rho = .25, .5
        self.key = dict(sign=9, cover=1., ratio=1., delta=(0.,0.))
        self.original = np.ones(27)
        h,k,title = twins.six.d5.model.PLAN['arms']['both']
        self.t = SimpleNamespace(lam=1., s=self.original, allocation=lambda states,policy: None,
                                 move=lambda states,z: self.transition(self.t, states, z)[:,1::2],
                                 m=SimpleNamespace(e=.25, late=.25, u=2., pickup_r=h*.25*.75,
                                                   flex_k=k*2., title_excluded=title,
                                                   p=SimpleNamespace(shock_scales=[1.,1.,1.,self.scale],
                                                                     shock_persistence=[0.,0.,0.,self.rho])))
        self.x = [self.opening(self.t, 1., 9, 1., None)[None]]
        for _ in range(2):
            self.x.append(self.t.move(self.x[-1], None).reshape(-1,27))
        self.v = [np.zeros((len(x),32)) for x in self.x]
        def layer(rows,worst,minimum):
            return dict(rows=rows, worst=worst, minimum=minimum)
        self.report = [dict(sign=sign, minimum=-.75, issues={
            'net_fee': {'0':layer([0],0,-.125), '2':layer([2,26],26,-.75)},
            'collateral': {'2':layer([26],26,0.)},
        }) for sign in (9,8)]

    def opening(self, t, cover, sign, ratio, delta):
        row = np.zeros(27)
        row[3] = self.scale if sign%2 else -self.scale
        return row

    def transition(self, t, states, z):
        x = np.repeat(states[:,None,:], 16, axis=1)
        x[:,:,0] = 8*x[:,:,0]+np.repeat(np.arange(8),2)
        x[:,:,1] += 1
        x[:,:,3] = self.rho*x[:,:,3]+np.tile([-self.scale,self.scale],8)
        x[:,:,4] = np.tile([0,1],8)
        return x

    def detail(self, t, states, z):
        row, layer = states[:,0], states[:,1]
        leaf = layer==2
        fee = np.select([layer==0,leaf & (row==2),leaf & (row==26)], [-.125,-.5,-.75], default=1.)
        collateral = np.where(leaf & (row==26), 0., 1.)
        ignored = np.full(len(states), -5.)
        return dict(margins=dict(net_fee=fee, collateral=collateral, urgency=ignored, inv=ignored, debt_D=ignored))

    @contextmanager
    def synthetic(self, detail=None):
        # Two dynamic layers have 16*(1+8) edges, using the actual census and its public entry point.
        with (patch.object(twins.six, 'layout'), patch.object(twins.six, 'EDGES', 144),
              patch.object(twins, 'PARENT_BATCH', 3), patch.object(twins.screen.old, 'root', self.opening),
              patch.object(twins.six.d5.model, 'opening', lambda model,state: state),
              patch.object(twins.screen.timed, 'transition', self.transition),
              patch.object(twins.screen.accounts, 'detail', detail or self.detail)):
            yield

    def test_counts_root_once_and_counts_both_twins_for_each_opening_sign(self):
        with self.synthetic():
            result = twins.census(self.t, self.x, self.v, self.key, self.report)
        self.assertEqual(result, dict(edges_per_sign=144, signs=2, reduced=8, expanded=14))
        self.assertIs(self.t.s, self.original)

    def test_fails_if_an_unretained_twin_has_an_extra_or_missing_violation(self):
        for row,value in ((10,-.25),(26,.125)):
            def altered(t, states, z):
                result = self.detail(t, states, z)
                mask = (states[:,0]==row) & (states[:,1]==2) & (states[:,4]==0)
                result['margins']['net_fee'][mask] = value
                return result
            with self.subTest(row=row), self.synthetic(altered):
                with self.assertRaisesRegex(ValueError, 'twin'):
                    twins.census(self.t, self.x, self.v, self.key, self.report)
                self.assertIs(self.t.s, self.original)

    def test_rejects_missing_unsorted_duplicate_and_out_of_range_addresses(self):
        for addresses,worst in (([26],26),([26,2],26),([2,2,26],26),([2,64],64)):
            report = deepcopy(self.report)
            report[1]['issues']['net_fee']['2'].update(rows=addresses, worst=worst)
            with self.subTest(addresses=addresses), self.synthetic():
                with self.assertRaisesRegex(ValueError, 'row bounds|violation addresses|sorted'):
                    twins.census(self.t, self.x, self.v, self.key, report)

    def test_rejects_wrong_worst_or_minimum_even_when_addresses_are_correct(self):
        for patch_entry in (dict(worst=2), dict(minimum=-.5)):
            report = deepcopy(self.report)
            report[0]['issues']['net_fee']['2'].update(patch_entry)
            with self.subTest(data=patch_entry), self.synthetic():
                with self.assertRaisesRegex(ValueError, 'layer minimum or worst'):
                    twins.census(self.t, self.x, self.v, self.key, report)

    def test_rejects_wrong_sign_duplicate_and_wrong_state(self):
        with self.synthetic():
            with self.assertRaisesRegex(ValueError, 'opening signs'):
                twins.census(self.t, self.x, self.v, self.key, [self.report[0]]*2)
            x = [a.copy() for a in self.x]
            x[0][0,18] += .01
            with self.assertRaises(AssertionError):
                twins.census(self.t, x, self.v, self.key, self.report)
            self.assertIs(self.t.s, self.original)


if __name__ == '__main__':
    unittest.main()
