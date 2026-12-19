"""Small exhaustive boxes, degenerate directions and fixed schedules."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import calendar_quotes as sched
from scripts.lc_evidence.record import read

box = sched.box


class CalendarBounds(unittest.TestCase):
    def test_endpoint_search(self):
        rng = np.random.default_rng(7207)
        for k,l in ((3,4),(5,2),(3,3)):
            for scale in (1.e-6,1.,1.e5):
                x,y = rng.normal(size=(2,6))*scale
                a,b = rng.normal(size=(6,k)),rng.normal(size=(6,l))
                a[:,0] = 0
                values = [(x+a@u)@(y+b@v) for u in product((-1.,1.),repeat=k)
                          for v in product((-1.,1.),repeat=l)]
                for sign,fn in [(1,min),(-1,max)]:
                    val,u,v,_ = box.optimize(x,y,a,b,sign)
                    self.assertTrue(np.isclose(val,fn(values),atol=1e-11,rtol=1e-12))
                    self.assertTrue(np.isclose(val,(x+a@u)@(y+b@v),atol=1e-11,rtol=1e-12))

    def test_portfolio(self):
        rng = np.random.default_rng(52)
        for i in range(7):
            a = rng.normal(size=(5,3))
            p = rng.normal(size=(5,4))*.25
            q = np.sort(rng.normal(size=(3,2)),axis=1)
            low,d,_,_ = sched.envelope(p,a,q)
            endpoints = np.asarray(list(product(*q)))
            self.assertAlmostEqual(low,(p.T@a@endpoints.T).min())
            weights = rng.dirichlet(np.ones(4),size=128)
            value = np.log(weights@np.exp(p).T)@a@endpoints.T
            self.assertGreaterEqual(value.min()+1e-12,low+d)
        with self.assertRaises(ValueError):
            sched.envelope(p,a,q[:,::-1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            box.optimize(np.zeros(3),np.ones(3),np.eye(3),np.eye(3),0)
        with self.assertRaises(ValueError):
            box.optimize(np.zeros(3),np.ones(3),np.zeros((3,1)),np.eye(3),1)

    def test_receipts(self):
        r = box.validate(read(box.OUT))
        t = sched.validate(read(sched.OUT))
        self.assertEqual((len(r['bounds']),len(r['simulation']),len(t['results'])),(12,91,6))
        for v,fn,k,field in [(r,box.validate,'simulation','target'),(r,box.validate,'bounds','low'),
                             (t,sched.validate,'results','arithmetic_lower')]:
            q = deepcopy(v)
            q[k][0][field] += .01
            with self.assertRaises(ValueError):
                fn(q)
