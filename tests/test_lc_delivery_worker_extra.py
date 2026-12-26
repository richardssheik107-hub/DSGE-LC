import unittest
from scripts.lc_evidence import delivery_worker_extra as e


def trace(step):
    return dict(raw=[1.]*6,score=[1.]*6,limit=1.,alpha=step,step=step)


class ExtraSteps(unittest.TestCase):
    def test_only_capped_numeric(self):
        rec = dict(artifact='saved',limit=1.,trace=[{}]*(e.run.P['iterations']+1))
        self.assertTrue(e.eligible(rec,'numerical'))
        self.assertFalse(e.eligible(rec,'accepted'))
        self.assertFalse(e.eligible(dict(rec,trace=rec['trace'][:-1]),'numerical'))
        self.assertFalse(e.eligible(dict(rec,limit=1.e-11),'numerical'))

    def test_failure_is_no_solution(self):
        row = dict(initial=1.,trace=[trace(0),trace(1)],failure='ArithmeticError')
        self.assertEqual(e.assessment(row,[]),('numerical',None))
        with self.assertRaises(ValueError):
            e.assessment(row,[{}])
        with self.assertRaises(ValueError):
            e.assessment(dict(row,artifact='x'),[])

    def test_stopping_and_shape(self):
        row = dict(initial=1.,trace=[trace(0),trace(1)],limit=1.)
        with self.assertRaisesRegex(ValueError,'continuation block'):
            e.assessment(row,[])
        with self.assertRaisesRegex(ValueError,'levels'):
            e.assessment(dict(row,trace=[trace(0),trace(.3)]),[])
        with self.assertRaisesRegex(ValueError,'levels'):
            e.assessment(dict(row,trace=[dict(trace(0),score=[1.]*5)]),[])

    def test_summary_never_assigns_a_floor_to_a_failure(self):
        res = e.summary([('accepted',dict(peak=1.e-12,dynamic=1,fourth=0,terminal=0)),
                         ('numerical',None),('other_checks',None)])
        self.assertEqual((res['accepted'],res['attempts'],res['dynamic']),(1,3,1))
        self.assertIsNone(e.summary([('numerical',None)])['peak'])
