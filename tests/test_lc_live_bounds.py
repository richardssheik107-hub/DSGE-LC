import unittest
from tests.lc_live_highs import setUpModule
import warnings
import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scripts.lc_evidence import live_bounds as agg


class Support(unittest.TestCase):
    def test_halfspace_extremes(self):
        rng = np.random.default_rng(2562)
        spot,front = rng.uniform(.5,2.,(2,8,16))
        mid = spot.mean(1)
        lo,hi = agg.bounds(spot,front,mid,.02)
        for i,c in enumerate(mid):
            for f,v in [(front[i],lo[i]),(-front[i],-hi[i])]:
                # Match other in-process HiGHS users. The global scheduler
                # cannot switch its configured thread count between tests.
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', category=OptimizeWarning,
                                            message='Unrecognized options detected: .*threads.*')
                    sol = linprog(f,A_ub=[spot[i],-spot[i]],b_ub=[c+.02,.02-c],
                                  A_eq=[np.ones(16)],b_eq=[1.],method='highs',
                                  options={'threads':1})
                self.assertTrue(sol.success)
                self.assertAlmostEqual(sol.fun,v,places=11)

    def test_flat_empty_and_exact_edge(self):
        a = np.array([[1.,1.,2.]]*3)
        b = np.array([[1.,2.,4.]]*3)
        lo,hi = agg.bounds(a,b,np.array([1.,.9,1.5]),0.)
        np.testing.assert_equal(lo,[1.,np.inf,2.5])
        np.testing.assert_equal(hi,[2.,-np.inf,3.])

    def test_repricing_not_roll(self):
        x = np.array([[1.,2.]])
        e,g,_,bad = agg.envelope(x,np.array([[2.,4.]]),np.ones((1,2,4)),
                                 np.ones(4),np.array([1.5]))
        self.assertFalse(bad.any())
        self.assertEqual(g.max(),0.)
        np.testing.assert_allclose(e[0,2,0],np.log(2.))
        np.testing.assert_allclose(e[0,2,1]+np.log(2.),e[0,2,2])
        self.assertAlmostEqual(agg.compare(np.arange(4.),[2.,4.])['gap'],.5)

    def test_public(self):
        summary = agg.validate(agg.read(agg.OUT))
        self.assertEqual(sum(i['parents'] for i in summary['cases']),9600)
