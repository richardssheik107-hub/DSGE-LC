"""Reference dates, mean bias and no future use in the #589 predictor."""
import unittest
import numpy as np

from scripts.lc_evidence import delivery_lag_recenter as r


class Recenter(unittest.TestCase):
    def test_history(self):
        dates = list(range(5))
        def row(day):
            return dict(score=day+1,d0=day,safe=dict.fromkeys(r.timing.FIT,day))
        a = {d:row(d) for d in dates}
        a[0]['safe']['opening_stock'] = None
        a[1]['safe']['target_announcement'] = 3
        z = r.prior(a,dates,'safe')
        self.assertFalse(z[:4].any())
        self.assertEqual(np.flatnonzero(z[-1]).tolist(),[1,2])
        x = np.arange(5.)
        u = r.correct(x,z)
        np.testing.assert_array_equal(u[:4], x[:4])
        self.assertEqual(u[4],2.5)
        with self.assertRaises(ValueError):
            r.correct(x,np.eye(5,dtype=bool))

    def test_offset_vs_covariance(self):
        x = np.zeros((22,4))
        x[:,1] = np.arange(22)/21+1
        q = x.copy()
        q[:,1] -= 3.
        clocks = {k:np.tri(22,k=-2,dtype=bool) for k in ('printed','safe')}
        a = r.diagnose({'observed':x,'544':q,'571':q},clocks,np.arange(22)<6)
        u = a['571']['all_targets']
        self.assertEqual(u['mean_product'],'negative')
        self.assertEqual(u['projections']['unchanged']['cross'],'negative')
        self.assertEqual(u['projections']['hindsight']['cross'],'positive')
        self.assertEqual(u['active']['safe'],20)

    def test_no_retiming(self):
        x = np.array([2.,3.,1.,-2.])
        mask = np.tri(4,k=-1,dtype=bool)
        a = r.correct(x,mask)
        x[3] = 100.
        np.testing.assert_equal(a[:3],r.correct(x,mask)[:3])
        with self.assertRaises(ValueError):
            r.release(r.ROOT)
