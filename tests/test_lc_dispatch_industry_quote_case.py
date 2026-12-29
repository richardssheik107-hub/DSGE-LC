"""Only synthetic inputs. No private data, writes or corrections."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_industry_quote_case as q


class QuoteCase(unittest.TestCase):
    def test_distance_in_standard_coordinates(self):
        for slope,gap,radius,expected in [
            ([1,1],1,[1,1],[.5,.5]), ([1,1],5,[1,1],[1,1]),
            ([2,1],2.75,[1,1],[1,.75]), ([.5,-1],1,[2,1],[1,-.5]),
            ([1,0],-2,[3,1],[-2,0]), ([1,1],0,[1,1],[0,0])]:
            np.testing.assert_allclose(q.quote_delta(slope,gap,radius),expected,rtol=0,atol=1e-14)
        for slope,gap,radius in [([0,0],0,[1,1]), ([1,2],np.nan,[1,1]),
                                 ([1],1,[1,1]), ([1,1],1,[1,0])]:
            with self.assertRaises(ValueError):
                q.quote_delta(slope,gap,radius)

    def test_no_plan_row_in_proposal(self):
        m = SimpleNamespace(p=SimpleNamespace(shock_persistence=(.5,.5)),primitive=(2,2),
                            now=1,later=.5)
        day = q.ARCHIVED[0]
        for plan in [1000.,-400.,np.nan]:
            signals = {day:(np.array([plan,.5]),np.array([[plan,plan],[.5,-1.]]))}
            with patch.object(q.local,'setup',return_value=(SimpleNamespace(m=m),{},None,{})),\
                    patch.object(q.local,'collect',return_value=signals),\
                    patch.object(q,'_premium',return_value=1.5):
                np.testing.assert_array_equal(q._proposal(Path(),day,'A')[2],[1,-.5])

    def test_rank_delivery_and_previous_natural_month(self):
        day = '2025-05'
        record = dict(day='2025-04-15',month='2025-04',rank='10',
                      code1=q.signals.curve.name(day,0),close1='2',spot='2',vol1='1',interest1='1')
        with patch.object(q.signals,'signed',return_value=[record]):
            self.assertEqual(q._premium(Path(),day,'B'),0.)
            for name,invalid in [('rank','9'),('code1','other'),('month','2025-03'),('vol1','0')]:
                with patch.dict(record,{name:invalid}),self.assertRaises(ValueError):
                    q._premium(Path(),day,'B')

    def test_scope(self):
        lab = q.ROOT.parent/'mock-private'
        batch = lab/'private-batch'
        stamp = 'a'*64
        self.assertEqual(len(q.signature()),64)
        for d in q.ARCHIVED:
            self.assertEqual(q._path(lab,d,0,'A',None,None,'load'),lab/'quote780'/d/'pair0')
            for action in ('run','verify'):
                with self.assertRaises(ValueError):
                    q._path(lab,d,0,'A',batch,stamp,action)
        d = q.CANDIDATES[0]
        self.assertEqual(q._path(lab,d,7,'B',batch,stamp,'verify'),batch/d/'pair7')
        for day,k,folder,token in [(d,True,batch,stamp),(d,8,batch,stamp),
                                   ('2025-04',0,batch,stamp),(d,1,batch,''),
                                   (d,1,lab/'quote780'/'other',stamp),(d,1,lab.parent,stamp)]:
            with self.assertRaises(ValueError):
                q._path(lab,day,k,'B',folder,token,'load')

    def test_two_signs_and_failures(self):
        ok = dict(sign=15,passed=True,fraction=1.,branches=9360,limit=1.e-8,failed=[],bad=[])
        other = dict(ok,sign=14)

        def review(checks,numerical=True,solution=(None,None)):
            with patch.object(q.case.original.screen,'verify',return_value=checks) as verify:
                result = q._review(None,solution,dict(sign=15),dict(numerical=numerical),{},'x')
                if solution is None:
                    verify.assert_not_called()
                self.assertEqual(result['checks'],checks)
                return result['passed']

        self.assertTrue(review([ok,other]))
        self.assertFalse(review([ok,other],False))
        self.assertFalse(review([],False,None))
        for checks in [[ok],[other,ok],[ok,ok],[ok,dict(other,branches=9359)],
                       [ok,dict(other,limit=np.nextafter(1.e-8,1.))],[ok,dict(other,failed=[1])],
                       [ok,dict(other,fraction=.99)],[ok,dict(other,bad=[2])]]:
            self.assertFalse(review(checks))


if __name__=='__main__':
    unittest.main()
