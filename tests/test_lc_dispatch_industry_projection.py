"""Synthetic checks of the training-only block attribution and unchanged #823 screen."""
import json
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import (dispatch_industry_dynamics as dyn,
                                 dispatch_industry_projection as proj,
                                 dispatch_industry_review as review)
from tests.test_lc_dispatch_industry_dynamics import sample


class NestedProjection(unittest.TestCase):
    def test_held_hat_against_direct_training_weights(self):
        rng = np.random.default_rng(827)
        n = 33
        x = np.column_stack((np.ones(52),rng.normal(size=(52,5))))
        w = rng.normal(size=(52,11)) + x[:,[1]]
        w[n] *= 20.
        y = rng.normal(size=52)
        low,delta,h,err = proj.nested(x,w,y,n)
        self.assertLess(err,1.e-11)
        def rows(z):
            return z[n:] @ np.linalg.lstsq(z[:n],np.eye(n),rcond=None)[0]
        short,full = rows(x),rows(np.column_stack((x,w)))
        for label,a in [('reduced',short),('full',full),('increment',full-short)]:
            np.testing.assert_allclose(h[label],(a*a).sum(axis=1),rtol=1.e-11,atol=1.e-11)
        self.assertGreater(h['full'][0],1.)
        np.testing.assert_allclose(delta,(full-short)@y[:n],atol=1.e-11)
        np.testing.assert_allclose(low,short@y[:n],atol=1.e-11)
        y[n:] += 123.
        w[n+1:] *= 10.
        u,d,_,_ = proj.nested(x,w,y,n)
        np.testing.assert_array_equal(u,low)
        self.assertAlmostEqual(d[0],delta[0])

    def test_rank_and_identical_support(self):
        a,c = sample()
        bundle = dyn.setup(a,c,55)
        t,full,y = dyn.specification(bundle,'relative','lfp',1)
        x,w = proj.split(full)
        np.testing.assert_array_equal(x,np.column_stack((np.ones(len(t)),t/12,
            *[bundle[0][k][t-2] for k in ('relative','p','lfp','ore')])))
        self.assertEqual(proj.split(dyn.specification(bundle,'p','install',1)[1])[0].shape,(52,5))
        w = w.copy()
        w[:,3] = x[:,1]
        with self.assertRaises(ValueError):
            proj.nested(x,w,y,33)

    def test_register_and_replay_both_spans(self):
        a,c = sample()
        spans = {}
        for end,size in [(55,19),(69,14)]:
            tape,baseline = dyn.analyse(a,c,end)
            data,summary = proj.compute(a,c,end,tape,baseline)
            json.dumps(summary,allow_nan=False)
            spans[str(end)] = summary['reduced']
            for k,v in summary['reduced'].items():
                private = data['reduced'][k]
                self.assertEqual(v['window']['n'],size)
                self.assertEqual(list(v['lags']),['1'])
                self.assertEqual(v['lags']['1']['k'],5 if k.startswith('p_') else 6)
                self.assertEqual(v['controls']['no_drift']['k'],v['lags']['1']['k']-1)
                self.assertEqual(set(private['perturbations']),set(tape[k]['perturbations']))
                self.assertEqual(private['perturbations']['2020-09']['n'],end-7)
                self.assertEqual(set(summary['blocks'][k]),set(dyn.RULES)-{'zero'})
                for rule,b in summary['blocks'][k].items():
                    z = data['blocks'][k][rule]
                    delta = np.subtract(tape[k]['history'][rule],private['history'][rule])
                    np.testing.assert_allclose(delta,z['delta'],atol=1.e-11)
                    self.assertAlmostEqual(b['mse_gap'],b['delta2']+b['cross'])
                    for label,h in z['leverage'].items():
                        self.assertEqual(b['leverage'][label]['month'],z['month'][np.argmax(h)])
                        self.assertAlmostEqual(b['leverage'][label]['mean'],np.mean(h))
        self.assertEqual(len(review.compare_spans(spans)),14)

    def test_no_suffix_and_no_nominal_shortcut(self):
        a,c = sample()
        tape,b = dyn.analyse(a,c,55)
        a['p'][55:] = np.nan
        _,result = proj.compute(a,c,55,tape,b)
        t,_,y = dyn.specification(dyn.setup(a,c,55,True),'p','lfp',1)
        x = np.column_stack((np.ones(len(t)),t/12,np.diff(np.log(a['p'][:55]))[t-2],np.diff(np.log(a['lfp'][:55]/a['days'][:55]))[t-2],
                             np.diff(np.log(a['ore'][:55]))[t-2]))
        slopes = np.linalg.lstsq(x,y,rcond=None)[0][-2:]
        np.testing.assert_allclose(result['reduced']['p_lfp']['controls']['nominal']['slope'],slopes,
                                   rtol=1.e-10,atol=1.e-10)

    def test_reject_revised_tape_or_score(self):
        a,c = sample()
        tape,b = dyn.analyse(a,c,55)
        changed = deepcopy(tape)
        changed['q_lfp']['history']['ore'][0] += .1
        with self.assertRaises(ValueError):
            proj.compute(a,c,55,changed,b)
        b['q_lfp']['window']['loss']['ore']['mae'] += .1
        with self.assertRaises(ValueError):
            proj.compute(a,c,55,tape,b)
