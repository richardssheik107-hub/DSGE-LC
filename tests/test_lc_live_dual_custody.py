import unittest
from copy import deepcopy

import numpy as np
from scripts.lc_evidence import live_dual_custody as d


class CurveInventory(unittest.TestCase):
    def test_weights(self):
        rng = np.random.default_rng(469)
        prior = rng.dirichlet(np.ones(4))
        raw = rng.normal(size=(4,8,4))
        obs = np.array([.25,.03])
        h = np.array([[.4,.04],[.04,.08]])
        for method in d.j.NEW:
            weights = d.probabilities(raw,prior,obs,h,.5,method)
            actual = weights@raw.reshape(-1,4)
            if method=='kernel':
                expected = d.c.conditional(raw,prior,.25,.5,'kernel')[0]
            else:
                expected = d.j.conditioned(raw,prior,obs,h,method)[0]
            np.testing.assert_allclose(actual,expected,atol=1.e-13)

    def test_hold_claims(self):
        r = deepcopy(d.validate(d.read(d.OUT)))
        r['cases']['dynamic']['combined']['cases']['last']['seven'] = [500,500]
        with self.assertRaises(ValueError):
            d.validate(r)
