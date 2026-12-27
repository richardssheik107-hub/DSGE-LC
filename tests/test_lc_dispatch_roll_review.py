import copy
import unittest
from scripts.lc_evidence import dispatch_roll_review as review


def fake(deep=False):
    control=[dict(sign=s,passed=True,raw_rows=[0.]*32,scaled_rows=[0.]*32) for s in (1,0)]
    new=copy.deepcopy(control)
    for x in new:
        x['passed']=False
        x['raw_rows'][7]=.01
        x['scaled_rows'][7]=.001
    def check(n):
        return [dict(sign=s,passed=True,branches=n) for s in (1,0)]
    obj=dict(five=control,renewed=new,stage='root_rejected',
             children=[dict(child=k,saved=True) for k in range(8)])
    if deep:
        for a in obj['children']:
            a.update(checks=check(74896),passed=True)
    else:
        obj.update(complete=True,four=control,future=check(74880))
    return obj


class TestRollReview(unittest.TestCase):
    def test_positive(self):
        for deep in (True,False):
            a=fake(deep)
            review.adjudicate(a,0,deep)
            self.assertEqual(review.metrics([a])['renewal']['raw']['groups']['bond']['over_pairs'],1)

    def test_reject_changed_control(self):
        for k in (2,31):
            for field in ('raw_rows','scaled_rows'):
                a=fake()
                a['renewed'][1][field][k]=1.e-11
                with self.assertRaises(ValueError):
                    review.adjudicate(a,0,False)

    def test_missing_child_or_wrong_stage(self):
        a=fake(True)
        a['children'][1]['checks'][1]['branches']-=1
        with self.assertRaises(ValueError):
            review.adjudicate(a,0,True)
        b=fake()
        b['stage']='consistent'
        with self.assertRaises(ValueError):
            review.adjudicate(b,0,False)

    def test_matched(self):
        a,b=fake(),fake(True)
        for x in b['renewed']:
            x['raw_rows'][7]=.009
        self.assertEqual(review.matched([a],[b])['raw']['lower'],1)
        self.assertEqual(review.matched([a],[b])['scaled']['equal'],1)
        b['five'][0]['raw_rows'][7]=1.e-11
        with self.assertRaises(ValueError):
            review.matched([a],[b])

    def test_rejected_child_kept(self):
        a=fake(True)
        a.pop('renewed')
        a['stage']='child_rejected'
        a['children'][1].update(passed=False,saved=False)
        review.adjudicate(a,0,True)
        self.assertEqual(review.metrics([a])['saved_children'],7)
        self.assertEqual(review.metrics([a])['children_in_fully_accepted_continuations'],0)
        self.assertIsNone(review.matched([fake()],[a]))

    def test_traces(self):
        entry=dict(alpha=0.,limit=.5,merit=.5,raw=[0.]*6,score=[0.]*5+[.5])
        check=dict(trace=[entry])
        review.trace_check(check,True)
        with self.assertRaises(ValueError):
            review.trace_check(check,False)
        with self.assertRaises(ValueError):
            review.trace_check(dict(check,error='ValueError',detail='Unknown'),True)
        entry['raw'][4]=float('nan')
        with self.assertRaises(ValueError):
            review.trace_check(check,True)
