import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_innovation_pair as s


class Errors(unittest.TestCase):
    def test_axes_and_triangle(self):
        v = np.array([[1.,0.],[0.,1.],[-1.,-1.],[0.,0.]])
        geometry = s.planes(v)
        y = np.r_[v,[[.6,.6]]]
        z = s.test(geometry,y)
        self.assertEqual(z['joint_only'],1)
        self.assertEqual(z['axes'],[0,0])
        self.assertEqual(z['outside'],1)
        self.assertAlmostEqual(z['origin'],1.2)
        self.assertAlmostEqual(z['drop'][0],min(s.test(geometry,np.delete(y,i,0))['shift'] for i in range(5)))
        h = s.test(geometry,v+[3.,2.])
        self.assertAlmostEqual(h['shift'],1.)

    def test_parts(self):
        x = np.random.default_rng(11).normal(size=(23,4))
        a = s.co(x)
        z = x[:,:2]+x[:,2:]
        self.assertAlmostEqual(sum(a['parts']),np.corrcoef(z.T)[0,1])

    def test_receipt(self):
        r = deepcopy(s.validate(s.read(s.OUT)))
        r['cases']['pooled']['physical'] -= 1
        with self.assertRaises(ValueError):
            s.validate(r)
