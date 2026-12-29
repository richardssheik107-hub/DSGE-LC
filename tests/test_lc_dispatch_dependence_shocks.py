import unittest
import numpy as np
from scripts.lc_evidence import dispatch_dependence_shocks as s


class Signs(unittest.TestCase):
    def test_two_laws(self):
        rng = np.random.default_rng(607)
        for d in (1,2,4):
            x = rng.standard_normal((2,8,8,2,d))
            x[:,:,:,0] = x[:,:,:1,0]
            y = rng.standard_normal((2,d))
            np.testing.assert_allclose(s.by_pattern(x,y),s.direct(x,y),atol=1.e-13,rtol=0.)

    def test_one_axis_only(self):
        for j in range(3):
            x = np.zeros((1,8,8,2,1))
            x[0,:,:,:,0] = ((np.arange(8)&s.BITS[j])>0)[:,None,None]
            v = s.by_pattern(x,np.zeros((2,1)))
            a = s.split(v)
            self.assertGreater(np.linalg.norm(a[j]),0.01)
            np.testing.assert_allclose(np.delete(a,j,axis=0),0,atol=1.e-13)

    def test_pure_interaction(self):
        x = np.zeros((8,2))
        x[-1] = [3.,6.]
        np.testing.assert_allclose(s.split(x),np.tile([1.,2.],(3,1)))

    def test_sign_layout(self):
        self.assertEqual((s.WEIGHTS>0).sum(1).tolist(),[8,4,4,2,4,2,2,1])
        np.testing.assert_array_equal(s.WEIGHTS.sum(1),np.ones(8))
