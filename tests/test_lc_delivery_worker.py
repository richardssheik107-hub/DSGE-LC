import unittest
from scripts.lc_evidence import delivery_worker as w


class Worker(unittest.TestCase):
    def test_newton_step_bound_preserves_full_transition(self):
        class Toy:
            def trial(self,x,v,update,alpha):
                return [x[0],x[0]+alpha*update], [v[0]+alpha*update]

            def measure(self,x,v):
                return dict(merit=100.,limit=200.)
        import numpy as np
        v = [np.zeros((1,32))]
        s,q,z = w.trial(Toy(),[np.zeros((1,32))],v,3.)
        self.assertEqual(z['alpha'],.25)
        self.assertEqual(z['step'],.75)
        np.testing.assert_array_equal(q[0],s[1])
        with self.assertRaises(ValueError):
            w.trial(Toy(),[np.zeros((1,32))],v,4000.)

    def test_frozen_order(self):
        a,b = map(w.pairs,range(2))
        self.assertEqual(len(a),len(b))
        self.assertEqual(len(a),88)
        self.assertFalse(set(a)&set(b))
        self.assertEqual(set(a+b),{(d,k) for d in w.src.DAYS for k in range(8)})

    def test_require_both_signs_and_numeric_checks(self):
        x = dict(sign=3,limit=0.)
        checks = [dict(sign=i,passed=True,scan=dict(branches=9360)) for i in (3,2)]
        self.assertTrue(w.accepted(x,checks))
        self.assertFalse(w.accepted(dict(x,limit=2*w.RAW),checks))
        self.assertFalse(w.accepted(dict(failure='error'),[]))
        with self.assertRaises(ValueError):
            w.accepted(x,checks[:1])
        with self.assertRaises(ValueError):
            w.accepted(x,checks[::-1])
        checks[1]['passed'] = False
        self.assertFalse(w.accepted(x,checks))
        checks[0]['scan']['branches'] -= 1
        with self.assertRaises(ValueError):
            w.accepted(x,checks)
