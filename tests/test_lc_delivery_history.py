import unittest
from types import SimpleNamespace

import numpy as np
from scripts.lc_evidence import delivery_history as h, delivery_history_replay as audit


class Example:
    def __init__(self):
        self.m = SimpleNamespace(positive_anchor=np.full(24,.25),e=.25,loss=.99,
                                 late=.4,c0=SimpleNamespace(q=.3))

    def allocation(self,x,w):
        y = self.m.positive_anchor*np.exp(w[:,:24])
        return dict(q=y[:,0],physical=y[:,17]-.2+.25*(.6*y[:,2]+.4*x[:,5])/.99)


class History(unittest.TestCase):
    def test_direction(self):
        t = Example()
        x,w = np.ones((1,27)),np.zeros((1,32))
        rng = np.random.default_rng(384)
        g = rng.normal(size=w.shape)*.1
        d = rng.normal(size=(1,32,27))
        for name in h.DENOMS:
            correction,slope = h.schur(t,[x],[w],[(g,d)],.7,name)
            def f(alpha):
                y = x.copy()
                y[0,18] += alpha*correction
                return h.target(t,y,w+alpha*(g+correction*d[:,:,18]),.7,name)[0]
            self.assertAlmostEqual(f(0.)+(f(.00001)-f(-.00001))/.00002,0.,9)
            self.assertGreater(abs(slope),1.e-11)

    def test_singular(self):
        with self.assertRaises(ValueError):
            h.schur(Example(),[np.ones((1,27))],[np.zeros((1,32))],
                    [(np.zeros((1,32)),np.zeros((1,32,27)))],.7,'ratio')

    def test_stock_constraint(self):
        y,w = [np.ones((1,27))],[np.zeros((1,32))]
        u = [(np.zeros((1,32)),np.zeros((1,32,27)))]
        with self.assertRaises(ValueError):
            h.proposal(None,y,w,u,-2.,1.)
        x,_ = h.proposal(None,y,w,u,-2.,.5)
        self.assertEqual(x[0][0,18],0.)
        self.assertEqual(y[0][0,18],1.)

    def test_preserve_failure(self):
        key = dict(month='2010-02')
        row = dict(key=key,passed=False)
        audit.match(row,key,'2010-02')
        with self.assertRaises(ValueError):
            audit.match(row,key,'2010-01')
