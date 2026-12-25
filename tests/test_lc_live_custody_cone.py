import unittest
from copy import deepcopy
from itertools import product

import numpy as np
from scripts.lc_evidence import live_custody_cone as c


class Direction(unittest.TestCase):
    def test_face_intersections(self):
        a = np.array([2.,0.,-1.])
        vertices = c.vertices(a)
        self.assertEqual(len(vertices),3)
        np.testing.assert_allclose(vertices[-1],[1/3.,0.,2/3.])
        self.assertFalse(len(c.vertices(-np.ones(3))))

    def test_all_monthends(self):
        rng = np.random.default_rng(468)
        moves = rng.normal(size=(12,4))
        stock = rng.normal(size=12)
        u = rng.normal(size=(4,12))
        edges = c.vertices(np.array([-.5,1.,2.,-3.]))
        actual = c.envelope(u,stock,moves,edges)
        direct = np.array([edges@u@(stock+moves@x) for x in product([0,1],repeat=4)])
        np.testing.assert_allclose(actual,direct.max(0))

    def test_move_strictly_inside(self):
        u = np.array([[1.,0.],[0.,0.]])
        b = np.array([[0.,-1.],[0.,1.]])
        proof = c.point(np.array([.5,.5]),u,b,np.array([1.,0.]),np.array([0.,1.]),
                        np.zeros((2,1)),np.ones(2))
        self.assertGreater(min(proof['gains']),0.)

    def test_aggregates(self):
        r = deepcopy(c.validate(c.read(c.OUT)))
        r['groups']['all']['cases']['last']['tail'] = 1
        with self.assertRaises(ValueError):
            c.validate(r)
