import unittest
from copy import deepcopy
from itertools import product

import numpy as np
from scripts.lc_evidence import live_custody_checks as c


class InclusionScenarios(unittest.TestCase):
    def test_endpoint_maximum(self):
        rng = np.random.default_rng(466)
        r = rng.normal(size=(7,12))
        z = rng.normal(size=(12,5))
        y,u,b = rng.normal(size=(3,4,12))
        d = np.stack([u,u,u,u,y,y,b])
        h = np.zeros_like(d)
        h[2:4] = -y
        w = rng.dirichlet(np.ones(4))
        a = .64
        worst = c.worst(r,d,h,w,a,list(range(7)),z)
        explicit = []
        for x in product((0,1),repeat=5):
            r1 = r.copy()
            r1[[1,3]] += z@x
            error = r1-a*(w@h)
            explicit.append((((error-a*(w@d))**2-error**2).sum(1))/(r*r).sum(1))
        np.testing.assert_allclose(worst,np.max(explicit,axis=0))
        c.verify_dates(r,d,h,w,a,list(range(7)),z,worst)

    def test_nested(self):
        v = deepcopy(c.validate(c.read(c.OUT)))
        v['categories']['all_fixed_all']['smm']['1.0'][1] = 'feasible'
        with self.assertRaises(ValueError):
            c.validate(v)
