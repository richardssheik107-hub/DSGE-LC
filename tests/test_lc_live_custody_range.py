import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_custody_range as c


class CustomerInventory(unittest.TestCase):
    def test_log_levels(self):
        weights = np.array([[.25,.75]])
        states = [np.array(x) for x in [[1.,2.],[.5,.7],[1.,3.],[1.,.1]]]
        curve,limit = c.evaluate(states,weights,[0.,.5,1.])
        self.assertAlmostEqual(curve[0,0],.75*np.log(1.5))
        self.assertAlmostEqual(limit,1.)
        self.assertLess(abs(curve[1,0]-curve[::2,0].mean()),limit/8.)
        with self.assertRaises(ValueError):
            c.evaluate([np.zeros(2),*states[1:]],weights,[0.])

    def test_common_endpoints_and_interpolation(self):
        rng = np.random.default_rng(463)
        levels = rng.uniform(.4,2.,size=(4,7))
        w = rng.dirichlet(np.ones(7),size=4)
        steps = np.linspace(.5,.6,11)
        curves,M = c.evaluate(levels,w,steps)
        x = np.repeat(curves[:,None,:],3,axis=1)*np.array([.25,.5,1.])[None,:,None]
        target = rng.normal(size=4)
        moves = rng.normal(size=(4,3))
        lower = c.interval(*x[::5],np.full(3,M*.1**2/8.),target,moves)
        for estimate in x:
            value = c.pairs(estimate,target,moves)
            self.assertTrue((value>=lower-1.e-11).all())
            for t in rng.uniform(size=(5,3)):
                combined = -estimate@(target+moves@t)
                self.assertTrue(((combined[:,None]+combined[None,:])/(target@target)
                                >= value[0]-1.e-11).all())

    def test_release(self):
        r = deepcopy(c.validate(c.read(c.OUT)))
        r['settings']['all']['fixed']['excluded'] += 1
        with self.assertRaises(ValueError):
            c.validate(r)
