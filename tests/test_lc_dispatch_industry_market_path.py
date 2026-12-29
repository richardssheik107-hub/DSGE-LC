import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_market_path as m


class MarketPath(unittest.TestCase):
    def setUp(self):
        self.y = np.full((2,3,4),.1)
        self.obs = self.y[0].copy()

    def test_levels_and_basis(self):
        x = np.array([[1.,2.,8.,8.]])
        v = m.panel(dict(spot=x,q=x,stock=x,forward=1.3*x))
        np.testing.assert_allclose(v[0,:,0],np.log([2,4,1]))
        np.testing.assert_allclose(v[0,:,3],np.log(1.3))

    def test_no_history_switch(self):
        self.y[0,0,0] = -.1
        self.y[1,1,3] = -.1
        a = m.score(self.y,self.obs,[0,1])['scores']['PB']
        self.assertEqual(a['direction'],dict(single=[1,1,2],prefix=[1,0,0]))

    def test_no_adjusted_quantity_credit(self):
        self.y[1,1,1] = .15
        a = m.score(self.y,self.obs,[1])['scores']
        self.assertEqual(a['PQIB']['close']['prefix'],[1,0,0])
        self.assertEqual(a['PB']['close']['prefix'],[1,1,1])

    def test_empty_and_duplicate(self):
        self.assertEqual(m.score(self.y,self.obs,[])['n'],0)
        with self.assertRaises(Exception):
            m.score(self.y,self.obs,[1,1])
