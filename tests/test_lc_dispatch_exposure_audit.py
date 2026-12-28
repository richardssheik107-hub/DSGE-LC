from itertools import product
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_exposure_audit as job


class ExposureAuditTests(TestCase):
    def setUp(self):
        m = SimpleNamespace(ns=27,nu=26,e=.25,late=.25,pickup_r=.09375,flex_k=.2,u=.2,
                            title_excluded=0.,c0=SimpleNamespace(q=2.),prob=np.full(16,1./16.),
                            eps=np.array(list(product((-1.,1.),repeat=4))))
        self.t = SimpleNamespace(m=m,clock=m,ix=1,mode='near',ns=27,nu=32,lam=1.,closure='worker',
                                 extra=False,prob=np.full(8,1./8.),volume=2.2,unit=.15)
        self.X = [np.zeros((8**i,27)) for i in range(5)]
        self.V = [np.zeros((8**i,32)) for i in range(5)]
        self.key = dict(sign=9)
        self.signs = [self.row(s) for s in (9,8)]

    @staticmethod
    def row(sign):
        return dict(sign=sign,passed=True,branches=9360,limit=1.e-12,fraction=1.,failed={},bad={},
                    maxima=dict(raw=0.,scaled=0.,leaf_raw=0.,leaf_scaled=0.,volume=0.,old_limit=0.),
                    minima=dict(strict=1.,wealth=1.,collateral=1.),
                    margins=[dict(month=i,n=8**i,over=0,nonpositive=0,binding=0,zero=0) for i in range(5)])

    def audit(self):
        with (patch.object(job.live_limits,'sizes',return_value={('near','max'):1.1}),
              patch.object(job.screen,'verify',return_value=self.signs) as verifier):
            result = job.audit(self.t,self.X,self.V,self.key)
        verifier.assert_called_once_with(self.t,self.X,self.V,self.key)
        return result

    def test_complete_original_signs_and_json_aggregate(self):
        result = self.audit()
        self.assertEqual(result,dict(passed=True,limit=1.e-12,signs=self.signs,edges=18720,failed=[],bad=[]))
        self.assertEqual(json.loads(json.dumps(result,allow_nan=False)),result)

    def test_old_transition_tolerance_and_failed_negative_sign_are_retained(self):
        row = self.signs[1]
        row['maxima']['transition_plan'] = 5.e-11
        row['minima']['wealth'] = -1.
        row.update(failed={'transition_plan':5.e-11},bad={'wealth':-1.},passed=False)
        result = self.audit()
        self.assertFalse(result['passed'])
        self.assertEqual(result['failed'],['transition_plan'])
        self.assertEqual(result['bad'],['wealth'])
        row['passed'] = True
        with self.assertRaisesRegex(ValueError,'Same signed tolerance'):
            self.audit()

    def test_rejects_missing_signed_edges_and_empty_margin_census(self):
        for field,value in (('sign',9),('branches',9359),('margins',[]),('limit',float('nan'))):
            with self.subTest(field=field), patch.dict(self.signs[1],{field:value}), self.assertRaises(ValueError):
                self.audit()

    def test_rejects_other_allowance_or_wrong_shape_before_replay(self):
        with (patch.object(job.live_limits,'sizes',return_value={('near','max'):1.1}),
              patch.object(job.screen,'verify') as verifier):
            self.t.volume = 2.1
            with self.assertRaisesRegex(ValueError,'near_max'):
                job.audit(self.t,self.X,self.V,self.key)
            self.t.volume = 2.2
            self.V[0] = np.ones((1,33))
            with self.assertRaisesRegex(ValueError,'ordinary four-step'):
                job.audit(self.t,self.X,self.V,self.key)
        verifier.assert_not_called()
