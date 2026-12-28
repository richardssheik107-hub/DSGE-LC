import unittest
import numpy as np
from scripts.lc_evidence import live_tree, dispatch_reserve_lp as lp, dispatch_reserve_minimum as analytic


class Reserves(unittest.TestCase):
    def test_open_and_constrained_cells_against_lp(self):
        rng=np.random.default_rng(20261228)
        n=90
        r=dict(qlo=rng.uniform(.25,.99,n),qhi=rng.uniform(.7,1.25,n),
               slo=rng.uniform(.2,.9,n),shi=rng.uniform(.5,1.3,n),
               cap=rng.uniform(-.3,.6,n),batch=rng.uniform(.15,.5,n),
               floor=rng.uniform(.05,.35,n),maximum=rng.uniform(-.05,.9,n),
               plo=np.full(n,.91),phi=np.full(n,1.1),offset=rng.uniform(-1.6,-.3,n),
               slope=rng.uniform(.2,3.,n),rush=rng.uniform(0.,.6,n),shift=rng.uniform(-.3,.1,n),
               gtol=np.full(n,1.e-8),itol=np.full(n,1.e-8))
        for cap in (None,rng.uniform(.4,1.,n)):
            z=dict(r,ceiling=cap)
            got=analytic.solve(z)
            self.assertTrue(got['feasible'].any() and not got['feasible'].all())
            for j in range(n):
                value=lp.minimum({k:v[j] if v is not None else None for k,v in z.items()})
                self.assertEqual(value is not None,got['feasible'][j])
                if value is not None:
                    self.assertAlmostEqual(value,got['minimum'][j],places=8)
