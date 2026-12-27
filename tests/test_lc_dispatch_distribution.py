import unittest
import numpy as np
from scripts.lc_evidence import dispatch_distribution as d


class TestDistribution(unittest.TestCase):
    def test_dates_equal_despite_different_depths(self):
        rng=np.random.default_rng(12)
        a,b=rng.normal(size=(2,64,4))
        base=d.moments([a,b])
        long=d.moments([np.tile(a,(8,1)),b])
        for k in ('between','within','mixed','independent'):
            np.testing.assert_allclose(base[k]['cov'],long[k]['cov'],atol=1.e-14)
        np.testing.assert_allclose(base['mixed']['cov'],d.covariance(np.vstack([a,b])),atol=1.e-14)

    def test_one_draw_each_by_direct_enumeration(self):
        rng=np.random.default_rng(43)
        a,b=rng.normal(size=(2,5,4))
        direct=[d.covariance(np.stack([x,y])) for x in a for y in b]
        np.testing.assert_allclose(d.moments([a,b])['independent']['cov'],np.mean(direct,axis=0),
                                   atol=1.e-14)

    def test_missing_or_singular(self):
        for a in (np.full((2,4),np.nan),np.eye(3),np.zeros((1,4))):
            with self.assertRaises(ValueError):
                d.covariance(a)
        with self.assertRaises(ValueError):
            d.corr(np.zeros((4,4)))

    def test_reject_invalid_matrix(self):
        a=np.eye(4)
        a[0,1]=a[1,0]=2.
        with self.assertRaises(ValueError):
            d.validate_matrix(dict(cov=a.tolist(),rho=2.))
