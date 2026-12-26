"""Falsification checks for frozen predecessor solves. No private data."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from itertools import product
import numpy as np

from scripts.lc_evidence import delivery_closure_verify as ver

sol = ver.sol


class FrozenParent(unittest.TestCase):
    def test_levels_and_shared_ancestor(self):
        center = np.zeros(27)
        p = NS(shock_scales=[.01,.02,.03,.04],inventory_survival=.94)
        m = NS(p=p,eps=np.array(list(product((-1.,1.),repeat=4))),
               primitive=[.02,.02,.03,.04],now=.5,c0=NS(q=1.,commitment=.3),e=.1)
        t = NS(m=m,lam=1.)
        base = center.copy()
        base[18] = 1.2-.1*.3/.94
        def root(t,amt,k,f):
            z = base.copy()
            z[:4] = t.m.eps[k]*t.m.p.shock_scales
            return z
        first = np.stack([root(t,1.2,k,1.) for k in range(1,16,2)])
        first[:,14:18] = [.01,.02,1.,1.1]
        with patch.object(sol.a,'root',side_effect=root),patch.object(sol.ck.timed,'center',return_value=center):
            twins,error = sol.all_signs(t,1.2,first)
            self.assertEqual(len(twins),16)
            self.assertLess(error,1.e-12)
            for key in [0,3,4,11,18,23,26]:
                wrong = first.copy()
                wrong[:,key] += .001
                with self.assertRaises(AssertionError):
                    sol.all_signs(t,1.2,wrong)
            wrong = first.copy()
            wrong[1,14] -= .001
            with self.assertRaises(AssertionError):
                sol.all_signs(t,1.2,wrong)

    def test_projected_is_not_an_independent_price_test(self):
        row = dict(all_owners=.01,kkt=5.e-11,plan=0.,plan_outside=0)
        self.assertFalse(sol.good_prior(row))
        self.assertTrue(sol.good_prior({**row,'all_owners':0.}))
        self.assertFalse(sol.good_prior({**row,'all_owners':0.,'plan_outside':1}))

    def test_missing_sign_cannot_be_filled_by_another_source(self):
        led = dict(ledger={'2026-06':dict(attempt=None,dates=['2026-08'])})
        self.assertIsNone(sol.seed(None,None,'2026-06',dict(amount=1.,dates=['2026-08']),[led]))

    def test_failed_attempts_and_public_aggregates(self):
        controls = [dict(receipt='a'*64,reference='b'*64,depth=d,steps=2,
                         known=0.,policy=0.,limit=0.,controls=0.) for d in (2,4)]
        n = 25
        cases = [dict(ix=i,mode=m,attempts=26,index='f'*64,causes={'accepted':n,'prior_condition':1},
                  solved=n,dates=n,rows=64*n,branches=n*ver.W,positive=controls,
                  local_sha256={'events.csv':'a'*64,'states.csv':'b'*64},
                  maxima={k:0. for k in ('raw','scaled','initial','dynamic','closure','prior')},
                  shift_signs={k:[0,0,n] for k in ('hI','hD','quote','plan')}) for i,m in ver.r.keys()]
        report = dict(id=495,scope='partial_slack',cases=cases)
        with patch.object(ver,'check_hashes'):
            ver.validate(report)
            for change in (dict(rows=64*n-1),dict(branches=n*ver.W//2),dict(causes=dict(accepted=n)),
                           dict(maxima={**cases[0]['maxima'],'prior':.001})):
                with self.assertRaises(ValueError):
                    ver.validate({**report,'cases':[{**cases[0],**change},*cases[1:]]})

    def test_future_failures_alone_must_be_representable(self):
        self.assertEqual(ver.W,16*9360)
        self.assertIn('future_condition',ver.CAUSES)


if __name__=='__main__':
    unittest.main()
