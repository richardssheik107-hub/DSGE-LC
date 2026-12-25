import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_filter as f


class SignalFilter(unittest.TestCase):
    def test_no_later_observation(self):
        y = np.arange(64.).reshape(16,4)
        for h in [1,2]:
            original = f.benchmark(y,h)
            for j in range(14):
                copy = y.copy()
                copy[j+3-h:] += 55
                b = f.benchmark(copy,h)
                for a,v in zip(original,b,strict=True):
                    np.testing.assert_array_equal(a[j],v[j])
            np.testing.assert_array_equal(original[0][0],y[2-h])

    def test_cost_before_demand(self):
        w = np.array([.25,.75])
        x = np.array([[-1.,1.],[1.,1.]])
        p = f.conditional(w,x,np.array([-1.,1.]),np.ones(2),False)
        q = f.conditional(w,x,np.array([-1.,1.]),np.ones(2),True)
        np.testing.assert_allclose(p,w)
        self.assertGreater(q[0],p[0])
        self.assertAlmostEqual(q.sum(),1.)

    def test_resampling_mass(self):
        result = f.systematic(['012','013','014'],np.array([.125,.5,.375]),8,.385)
        self.assertEqual(result,{'012':1,'013':4,'014':3})
        with self.assertRaises(ValueError):
            f.systematic(['013','012'],np.array([.5,.5]),8,.25)

    def test_unfiltered_dates(self):
        r = f.validate(f.read(f.OUT))
        self.assertEqual(sum(len(q['panels']) for q in r['cases']),6)
        bad = deepcopy(r)
        bad['cases'][0]['panels'][0]['complete'] = not bad['cases'][0]['panels'][0]['complete']
        with self.assertRaises(ValueError):
            f.validate(bad)
