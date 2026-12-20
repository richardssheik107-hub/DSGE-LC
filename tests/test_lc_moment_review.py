"""Independent finite-sample and separation checks; no licensed observations in these tests."""
import unittest

import numpy as np

from scripts.lc_evidence import moment_review as mr


class MomentReviewTests(unittest.TestCase):
    def test_support_and_witnesses(self):
        v = mr.validate(mr.read(mr.OUT))
        self.assertEqual(v['clock']['outside'],['2025-01','2025-02'])
        self.assertEqual(list(mr.I),list(range(35,63)))
        self.assertEqual(list(mr.J),list(range(37,69)))
        for name,d in v['windows'].items():
            self.assertEqual(len(d['records']),15)
            for key in ('drop_both_variances','drop_lag_variance'):
                self.assertLess(d['records'][key+'_price']['high'],1.e-10)
                self.assertGreater(d['records'][key+'_plus_plan']['safe'],.02)
            target = mr.read(mr.HULL)['windows'][name]['empirical']['lag_miss']
            p = d['records']['drop_both_variances_plus_plan']['constraint']
            self.assertGreater(target,p['lag_error_cap_01'])
            self.assertGreater(p['lag_error_cap_01'],p['lag_error_cap'])
            self.assertGreater(p['lag_error_cap'],d['first_three']['lag_error'])
            self.assertLess(d['first_three']['first_three'],1.e-10)
        self.assertEqual(v['replays']['133']['all']['counts']['five'],6)
        c = v['replays']['142']['both']['counts']
        self.assertEqual([c['five'],c['five_K'],c['five_K_and_rate']],[148,99,88])

    def test_lag_and_revision_dates(self):
        # One sign affects current plan through revision and next month's production as forecast.
        a = np.zeros((69,21,4))
        a[0,0,0] = 3.
        a[0,1,0] = 2.
        a[0,4,0] = a[1,1,0] = 4.
        update = np.array([.75,0.,0.,0.])
        eps = np.zeros((1,69,4))
        eps[0,41,0] = 1.
        y,_ = mr.independent_path(eps,a,update)
        x,l,q,f = [z[0,5:9] for z in y]
        np.testing.assert_allclose(x,[0,3,-3,0])
        np.testing.assert_allclose(l,[0,0,3,-3])
        np.testing.assert_allclose(q,[0,2,2,-4])
        np.testing.assert_allclose(f,[0,.75,2,-4])
        kernels,_ = mr.kernels(a,update)
        for cell,vec in zip(y,kernels,strict=True):
            np.testing.assert_allclose(cell[0],vec[:,41,0])

    def test_deleting_matches_does_not_delete_news(self):
        # Keep July's June news and July's own June price lag.
        a = np.zeros((69,21,4))
        a[[0,1],0,0] = [1.,4.]
        raw,_ = mr.kernels(a,np.zeros(4))
        keep = np.arange(28)!=6
        self.assertEqual(raw[0][keep][6,41,0],3.)
        self.assertEqual(raw[1][keep][6,41,0],1.)

    def test_centering_can_create_a_cross_moment(self):
        a,b = np.zeros((4,4,3)),np.zeros((4,4,3))
        a[1,0,2] = 2.
        b[0,0,0] = -1.
        self.assertEqual(float(np.sum(a*b)),0.)
        self.assertAlmostEqual(mr.cov(a,b)[0,2],1./12.)
        # A bilinear form in arbitrary correlated shocks also agrees after demeaning.
        v = np.array([.4,.8,1.2])
        x,y = a@v,b@v
        z = np.sum((x-x.mean(0))*(y-y.mean(0)))/3
        self.assertAlmostEqual(v@mr.cov(a,b)@v,z)

    def test_nonconservative_bounds_are_rejected(self):
        B = np.eye(3)[None]
        M = np.array([[np.diag([.1,.2,.3])]])
        info = dict(certificate=[1.],lower=.1,upper=.1,atoms=[
                   dict(id=0,unit=[1.,0.,0.],weight=1.)])
        r,_ = mr.certify(B,M,[0],info)
        self.assertLess(r['safe'],.1)
        for bad in (dict(lower=.101),dict(certificate=[1.2]),dict(upper=.15)):
            with self.assertRaises(ValueError):
                mr.certify(B,M,[0],dict(info,**bad))

    def test_tampered_record_rejected(self):
        r = mr.read(mr.OUT)
        r['windows']['all']['records']['drop_both_variances_plus_plan']['constraint']['at_least'] = .4
        with self.assertRaises(ValueError):
            mr.validate(r)


if __name__=='__main__':
    unittest.main()
