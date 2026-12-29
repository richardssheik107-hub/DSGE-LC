"""#916 negative controls for the #915 receipt and the joint support certificate."""
from copy import deepcopy
from fractions import Fraction as F
import unittest

from scripts.lc_evidence import dispatch_hours_weights as w


class TestWeights(unittest.TestCase):
    def setUp(self):
        self.source = w.read(w.h.PUBLIC)

    def rejected(self,path,value):
        a = deepcopy(self.source)
        d = a
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
        with self.assertRaises(ValueError,msg=str(path)):
            w.receipt(a)

    def test_retained(self):
        w.receipt(self.source)

    def test_sign_and_counts(self):
        self.rejected(('checks',1,'sign'),9)
        a = deepcopy(self.source)
        a['checks'][0]['branches']-=30
        a['checks'][1]['branches']+=30
        with self.assertRaises(ValueError):
            w.receipt(a)

    def test_verdict_and_ledger(self):
        for key,value in (('passed',False),('failed',['cash']),('bad',['collateral']),
                          ('margin_failure',True),('worker_binding',8**6+1),
                          ('cash',1.e-6),('transition',1.e-5),('constraint',1.e-4),('peak',9.e-9)):
            self.rejected(('checks',1,key),value)
        for key in w.PEAKS:
            self.rejected(('final_accounts',6,key),1.e-5)

    def test_misleading_exit(self):
        self.rejected(('limits',1),.01)
        self.rejected(('limits',0),9.e-9)
        self.rejected(('cuts',1),1)
        self.rejected(('code',),'iterations')
        self.rejected(('final','salt'),1.)
        self.rejected(('switches',6),{'flex':1})
        self.rejected(('changes','q'),float('nan'))
        self.rejected(('private',),'0'*64)

    def test_feedback(self):
        self.rejected(('feedback','scaled','E35'),10.)
        self.rejected(('feedback','scaled','E35'),1.e-6)
        self.rejected(('feedback','raw','row'),23)
        self.rejected(('feedback','passed'),True)
        self.rejected(('initial_feedback','raw','limit'),-1.)

    def test_incomplete_parity(self):
        r = dict(child=3,count=2,code='internal',previous='p',parity=[12,12],workers=4,
                 failed_trials=[],detail='',last=1)
        steps = [dict(state=2),dict(state=1)]
        w.checkpoint(r,2,'p',steps)
        for parity in ([12],[12,12,12],[12,11]):
            with self.assertRaises(ValueError):
                w.checkpoint(dict(r,parity=parity),2,'p',steps)

    def test_negative_support_requires_absolute_allowance(self):
        point = (F(1),F(0),F(0),F(0))
        r = w.separate(F(1),point,[point]*7,F(1))
        self.assertLess(r['B'],0)
        self.assertEqual(r['raw'],0)
        self.assertEqual(r['excess'],-w.TAU*(1+abs(r['B'])))
        self.assertEqual(r['max_in_real'],0)

    def test_common_weights_can_fail_with_coordinate_support(self):
        a,b = (F(1),F(1),F(0),F(0)),(F(0),)*4
        points = [a]*3+[b]*4
        r = w.separate(F(1),(F(0),F(1),F(0),F(0)),points,F(1))
        self.assertGreater(r['excess'],0)
        self.assertLess(r['max_in_real'],r['q_if_active_fixed'])
        self.assertLess(r['max_in_real'],r['active_if_q_fixed'])
        for wrong in (points[:-1],points+[b]):
            with self.assertRaises(ValueError):
                w.separate(F(1),a,wrong,F(1))

    def test_weak_numeric_slack_is_not_a_separator(self):
        origin = (F(0),)*4
        target = (F(0),w.TAU,F(0),F(0))
        result = w.separate(F(1),target,[origin]*7,F(1))
        self.assertGreater(result['raw'],0)
        self.assertLess(result['excess'],0)
        self.assertEqual(result['max_in_u'],0)

    def test_aggregate(self):
        body = w.read(w.PUBLIC)
        self.assertEqual(w.verify(body)['excess_1e12'],870536)
        body['aggregate']['branch']=3
        body['aggregate_sha256']=w.canonical(body['aggregate'])
        with self.assertRaises(ValueError):
            w.verify(body)


if __name__=='__main__':
    unittest.main()
