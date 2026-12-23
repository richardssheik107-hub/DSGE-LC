"""Independent cross-product arithmetic, exception accounting and calendar boundaries."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import candidate_omission as co
from scripts.lc_evidence.record import read


class TestCandidateOmission(unittest.TestCase):
    def test_pairwise(self):
        rng = np.random.default_rng(1105)
        x,y = rng.normal(size=(2,24,15))
        for cnt in (0,1,2):
            for j in range(15-cnt+1 if cnt else 1):
                ix = np.delete(np.arange(15),np.arange(j,j+cnt))
                u,v = x[:,ix],y[:,ix]
                i,k = np.triu_indices(len(ix),1)
                p,q = u[:,i]-u[:,k],v[:,i]-v[:,k]
                den = np.sqrt((p*p).sum(1)*(q*q).sum(1))
                np.testing.assert_allclose(co.correlation(u,v),(p*q).sum(1)/den,
                                           atol=1.e-12,rtol=0.)

    def test_snapshot(self):
        v = co.validate(read(co.OUT))
        records = v['report']['extended']
        for name,month in [('1','2025-08'),('2','2025-07')]:
            rec = records[name]
            self.assertEqual(rec['exceptions'],{month:10})
            self.assertEqual(rec['majority'][0],rec['n'])
            self.assertEqual(rec['majority'][2],rec['n']-10)
            self.assertLessEqual(rec['last_removed'][1][2],128)
            self.assertGreater(rec['last_removed'][0][0],128)
        self.assertEqual(sum(z['n'] for by in v['report'].values() for z in by.values()),520)

    def test_inconsistent_counts(self):
        v = deepcopy(read(co.OUT))
        v['report']['extended']['1']['exceptions'] = {}
        with self.assertRaises(ValueError):
            co.validate(v)


if __name__=='__main__':
    unittest.main()
