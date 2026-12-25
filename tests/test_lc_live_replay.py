import unittest
import numpy as np
from scripts.lc_evidence import live_replay as s


class Weighting(unittest.TestCase):
    def test_information_clock(self):
        z = np.array([[[1.,-1.,1.],[-1.,1.,1.],[-1.,1.,1.],[1.,1.,-1.]]])
        y = s.schedule(z,np.ones(2),(.25,.5,.25))
        np.testing.assert_allclose(y[0,:,0],[.25,.25,-.5,-.5])
        np.testing.assert_array_equal(y[:,:,1],z[:,:,1])
        states = np.concatenate([y,-y],axis=0)
        observed = y.copy()
        observed[0,:2,0] += 12
        d,c = s.deviations(states,observed,(1.,1.),2)
        self.assertAlmostEqual(d[0,0],0.)
        self.assertAlmostEqual(c[0,0],0.)
        b = s.kernel(d,c,'both',1.)
        self.assertAlmostEqual(b[0,1]/b[0,0],np.exp(-9.))
        np.testing.assert_allclose(s.kernel(d,c,'prior',.5),[[.5,.5]])

    def test_leave_one_out(self):
        rng = np.random.default_rng(1)
        x,y,z = rng.normal(size=(3,14,4))
        summary = s.compare(x,y,z)
        w = []
        for j in range(14):
            ix = np.arange(14)!=j
            w.append(s.metrics(x[ix],z[ix])['joint']**2-s.metrics(x[ix],y[ix])['joint']**2)
        np.testing.assert_allclose(summary['drop'],[min(w),max(w)],atol=1e-12,rtol=0)

    def test_source_and_coverage(self):
        x = s.validate(s.read(s.OUT))
        self.assertEqual(len(x['trials']),12)
        for trial in x['trials']:
            if not trial['passed']:
                self.assertNotIn('central',trial)
                continue
            self.assertEqual(trial['sensitivities'],96)
            self.assertEqual(trial['central']['prior']['corr'],[None]*4)
            self.assertEqual(trial['central']['prior']['zero'],trial['zeros']/4096.)
