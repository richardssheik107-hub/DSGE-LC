import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_replay as c


class Replay(unittest.TestCase):
    def test_allow_one_residual_for_both(self):
        z = dict(spotref=1.,pref=1.,prob=np.full(8,.125),M_D=np.ones(8),late=.25)
        self.assertTrue(c.common(z,dict(parent=1.e-12,child=np.zeros(8))))
        self.assertFalse(c.common(z,dict(parent=1.95e-8,child=np.full(8,-1.6e-8))))
        self.assertTrue(c.common(z,dict(parent=1.95e-8,child=np.full(8,1.6e-8))))

    def test_pilot(self):
        block = [[dict(code='open'),dict(code='physical')] for _ in range(128)]
        block[4][1] = block[5][1] = dict(code='open')
        d = c.job.selected({'w':block},['w'])
        self.assertEqual(len(d),130)
        self.assertEqual([k[1:5] for k in d if k[5]],[(0,0,0,0),(0,0,4,1),(1,0,0,0)])
        self.assertEqual(len(c.job.addresses(d,False,1)),63)

    def test_two_plans(self):
        market = dict(qs=False,price=False,price_sign=False,joint=False)
        one = dict(status='strict',primary=True,continued=False,market=market)
        two = dict(status='unknown',primary=True,continued=True,market=market)
        x = c.compare([dict(primary=one,continued=one),dict(primary=two,continued=one)])
        self.assertTrue(x['continued']['B'] and x['primary']['B'] and x['primary']['A'])
        self.assertFalse(x['continued']['A'])
        with self.assertRaises(ValueError):
            c.label(True,(True,False))

    def test_level_clock(self):
        z = dict(Q=3.,P=10.,stock=4.,P1=np.full(8,10.),P2=np.full((8,8),10.),
                 F1=np.full(8,10.),F2=np.full((8,8),10.),
                 stock1=np.full(8,4.),stock2=np.full((8,8),4.))
        y = np.zeros((2,4))
        x = np.ones(92)
        x[1:3] = 0.
        self.assertTrue(c.market(z,y,x,0,0)['joint'])
        z['P2'][0,0] = 10.01
        self.assertFalse(c.market(z,y,x,0,0)['price'])
        y[1,[0,3]] = [.002,-.002]
        self.assertTrue(c.market(z,y,x,0,0)['price'])
        x[5] = 1.01
        self.assertFalse(c.market(z,y,x,0,0)['qs'])
