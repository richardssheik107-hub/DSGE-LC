import unittest

import numpy as np

from scripts.lc_evidence import schedule_envelope as se
from scripts.lc_evidence import execution_residual as er


class TestScheduleEnvelope(unittest.TestCase):
    def test_public(self):
        v = se.validate(se.read(se.OUT))
        self.assertEqual([a['separated'] for a in v['solutions']],
                         [True,False,True,False,True,True,True,True])
        v['solutions'][0]['gap'] += 1
        with self.assertRaises(ValueError):
            se.validate(v)

    def test_whitening(self):
        B = np.array([[3.,-.3],[-.3,.5]])
        m = np.array([B,[[.5,.3],[.3,0.]]])
        p,f = se.whiten([(m,B)])
        np.testing.assert_allclose(f[0,0],np.eye(2),atol=1e-12)
        np.testing.assert_allclose(p[:,0],1)

    def test_correlation_matters(self):
        # At unit output variance the second moment can equal one only at joint loading.
        data = np.array([[1.,1.]])
        b = np.eye(2)
        p,f = se.whiten([(np.stack((b,1.-b)),b)])
        self.assertAlmostEqual(se.separation(data,p,None)['gap'],1.)
        self.assertFalse(se.separation(data,p,f)['separated'])

    def test_projections(self):
        m = er.pi.empirical.months(*er.PLAN['window'])
        groups = list(er.projections(m,m[:16]))
        self.assertEqual(len(groups),110)
        for _,W,n in groups:
            self.assertAlmostEqual(W.sum(),0.)
            self.assertLessEqual(np.trace(W),n)
        y = np.random.default_rng(14).standard_normal(28)
        mask = np.delete(y,[2,3])
        W = next(a for k,a,n in groups if k=='drop_2_2')
        self.assertAlmostEqual(y@W@y,np.var(mask)*26)

    def test_execution(self):
        v = er.validate(er.read(er.OUT))
        self.assertEqual(sum(t['joint'] for t in v['cases']),0)
        self.assertEqual(max(t['above'][0] for t in v['cases']),8)
        self.assertLess(v['checks'][0]['psd_high'],v['checks'][0]['printed'][0])
        self.assertGreater(v['checks'][1]['psd_high'],v['checks'][1]['main'])
        self.assertGreater(v['deletions'][0]['printed_gap'],0)
        self.assertLess(v['deletions'][2]['gap'],0)
        v['cases'][0]['n'] -= 1
        with self.assertRaises(ValueError):
            er.validate(v)

    def test_unpredictable_means_and_centering(self):
        # Price lag t uses the preceding shock. Output contains only a current shock.
        w = np.eye(28)-1/28
        q = np.kron(np.eye(29)[1:,:,None],np.eye(3)[None])
        change = np.kron(np.eye(29)[:-1,:,None],np.eye(3)[None])
        z = np.array([change,change,q,q]).reshape(1,4,28,-1)
        t = er.compress(w,z)
        self.assertAlmostEqual(t['nominal_high'],-1/28)
        self.assertAlmostEqual(t['psd_high'],-1/28)
