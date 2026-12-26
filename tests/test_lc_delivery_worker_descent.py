"""Sufficient decrease and independent residual control on a small deterministic fixture."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import delivery_worker_descent as d


class Descent(unittest.TestCase):
    def test_allowed(self):
        a = dict(limit=.15, squares=2.)
        q = dict(limit=.17, squares=1.)
        self.assertTrue(d.rule(a,q,.1,.5))
        for b in (dict(q,limit=.4),dict(q,squares=2.),dict(q,squares=np.nan)):
            self.assertFalse(d.rule(a,b,.1,.5))
        self.assertFalse(d.rule(a,q,1.01,.5))
        self.assertFalse(d.rule(a,q,.1,0.))

    def test_all_rows(self):
        m = SimpleNamespace(c0=SimpleNamespace(output=1.),p=SimpleNamespace(debt_floors=[0.]))
        def rows(x):
            z = np.zeros((len(x),32))
            z[:,12] = 3.
            return z
        t = SimpleNamespace(m=m, measure=lambda x,v: dict(limit=3., score=[3.]*5),
                            allocation=lambda x,v: dict(next_bonds=np.ones((len(x),1))),
                            equations=lambda x,z,f,s: rows(x), residual=lambda x,v: rows(x))
        state = [np.zeros((8**j,27)) for j in range(5)]
        u = [np.zeros((8**j,32)) for j in range(5)]
        r = d.measure(t,state,u)
        self.assertEqual(r['squares'],45.)
        self.assertEqual(r['columns'],[12]*5)
        self.assertEqual(r['worker_faces'],[0]*5)
        t.measure = lambda x,v: dict(limit=3.,score=[1.]*5)
        with self.assertRaisesRegex(ValueError,'scaled'):
            d.measure(t,state,u)

    def test_private_only(self):
        with self.assertRaisesRegex(ValueError, 'Separate'):
            d.execute(d.ROOT,1,'free',0,'run')
