"""Fixed-entry forecast restrictions."""
import unittest

import numpy as np
from scripts.lc_evidence import dispatch_bridge_curve as s


class Pricing(unittest.TestCase):
    def test_sign(self):
        for sign in (1,-1):
            z = sorted([sign*2.,sign*3.])
            y = sorted([sign*.75,sign*1.])
            self.assertEqual(s.interval(*z,*y),(.25,.5))
        self.assertIsNone(s.interval(2.,3.,-1.,-.1))
        self.assertIsNone(s.interval(-2.,-1.,.1,2.))

    def test_zero(self):
        self.assertEqual(s.interval(0,0,-1,1),(0.,1.))
        self.assertEqual(s.interval(-1,1,0,0),(0.,1.))
        self.assertIsNone(s.interval(0,0,1,2))
        self.assertEqual(s.interval(1,1,0,0),(0.,0.))
        self.assertIsNone(s.interval(.8,.4,0,1))

    def test_closed(self):
        self.assertEqual(s.cover([[(0,.4)],[(.4,.6)]])['all'],[[.4,.4]])
        groups = [[(0,.1),(.3,.7)],[(.05,.4)]]
        self.assertEqual(s.cover(groups)['all'],[[.05,.1],[.3,.4]])
        self.assertEqual(s.cover([[],[(0,.8)]])['maximum'],1)

    def test_independent_moves(self):
        z = np.zeros((8,6))
        y = np.zeros(6)
        y[4:] = [.4,.2]
        row = s.project(y,z)
        self.assertTrue(row['legs'])
        self.assertFalse(row['price'])
        self.assertAlmostEqual(row['entry'],.37)
        y[0] = .4
        row = s.project(y,z)
        self.assertTrue(row['joint'])
        self.assertEqual(row['price'],row['legs'])

    def test_same_branch(self):
        z = np.zeros((8,6))
        z[:4,2] = .2
        z[4:,3] = .1
        row = s.project(np.zeros(6),z)
        self.assertTrue(row['physical'] and row['enlarged'])
        self.assertEqual(row['joint'],[])
        self.assertFalse(row['joint_free'])

    def test_against_elimination(self):
        rng = np.random.default_rng(959)
        for lo,hi,u,v in rng.uniform(-1,1,(100,4)):
            lo,hi = sorted([lo,hi])
            u,v = sorted([u,v])
            result = s.interval(lo,hi,u,v)
            for rho in np.linspace(.01,1,21):
                self.assertEqual(result is not None and result[0]<=rho<=result[1],
                                 min(hi,v/rho)>=max(lo,u/rho))

    def test_signed_summary(self):
        self.assertTrue(s.verify(s.read(s.PUBLIC)))
