import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_factor_mix as a


class Comovement(unittest.TestCase):
    def test_zero_mean_contrasts(self):
        rng = np.random.default_rng(42)
        y = rng.normal(size=(13,4))
        g = rng.normal(size=13)
        z = rng.normal(size=(13,8,4))
        r = a.fit(y,z,g)
        flat = z.reshape(-1,4)
        for (i,j),p in zip(a.PAIRS,r['pairs'],strict=True):
            self.assertAlmostEqual(p['actual'],np.corrcoef(y.T)[i,j])
            self.assertAlmostEqual(sum(p['contribution']),np.corrcoef(flat.T)[i,j])
            weighted = np.cov(flat.T,ddof=0)[i,j]/np.prod(y.std(0)[[i,j]])
            self.assertAlmostEqual(weighted,sum(p['scaled']))
            self.assertAlmostEqual(weighted,sum(p['model_projection']))
            lo,hi = p['deletion']['model']
            for ix in range(13):
                u = np.delete(z,ix,0).reshape(-1,4)
                self.assertTrue(lo-1.e-10<=np.corrcoef(u.T)[i,j]<=hi+1.e-10)

    def test_interaction_does_not_count_as_demand(self):
        u = a.ORDER[::2]
        terms = np.column_stack([u[:,0]*u[:,1],u[:,1],u[:,2],u[:,0]])
        z = np.stack([terms]*10)
        m,f = a.transform(z)
        np.testing.assert_allclose(m,0.)
        np.testing.assert_allclose(f[:,3,0],1.)
        np.testing.assert_allclose(f[:,:3,0],0.)
        z[2,0,1] = np.nan
        self.assertIsNone(a.fit(None,z,None))

    def test_unchanged_receipt(self):
        d = deepcopy(a.validate(a.read(a.OUT)))
        p = next(t['pairs'][0] for c in d['cases'] for b in c['panels'].values() for t in b)
        p['actual_split'][0] += .002
        with self.assertRaises(AssertionError):
            a.validate(d)
