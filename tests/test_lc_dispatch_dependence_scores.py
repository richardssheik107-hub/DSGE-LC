import unittest
import numpy as np
from scipy.spatial.distance import pdist
from scripts.lc_evidence import dispatch_dependence_scores as d


class DependenceTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2,8,8,2,4))
        self.x[0,:,:4,1,:] = 2.
        self.x[1] += 10.
        self.x[:,4:] += 1.

    def test_unchanged_marginals(self):
        a,b = [d.cloud(self.x,k) for k in (False,True)]
        for h in (0,1):
            for i in range(2):
                first = a.reshape(2,64,2,4)[i,:,h]
                second = b.reshape(2,512,2,4)[i,:,h]
                np.testing.assert_array_equal(np.sort(second,0),np.repeat(np.sort(first,0),8,axis=0))
        self.assertGreater(np.mean((a[:,0,0]-a[:,1,0])**2)*0.5,0)
        self.assertFalse(np.any((b[:,0,0]>5)!=(b[:,1,0]>5)))
        self.assertGreater(np.var(b[:,0,0]-b[:,1,0]),np.var(a[:,0,0]-a[:,1,0]))

    def test_mixed_parents(self):
        z = d.cloud(self.x,True)
        y = np.zeros((2,4))
        a,b = d.energy(z,y,31)
        self.assertAlmostEqual(a,np.mean(np.linalg.norm(z,axis=(1,2))))
        self.assertAlmostEqual(b,pdist(z.reshape(len(z),-1)).sum()/len(z)**2)
        self.assertGreater(b,sum(d.energy(v,y)[1] for v in np.split(z,2))/2)

    def test_basis_level(self):
        z = np.array([[1.,2.,3.,4.],[5.,6.,7.,8.]])
        np.testing.assert_array_equal(d.cumulative(z),[[1,2,3,4],[6,8,10,8]])
        self.assertEqual(z[1,0],5.)

    def test_no_conditioning_on_next(self):
        self.x[1,0,3,0,1] = -1
        with self.assertRaises(ValueError):
            d.cloud(self.x,True)

    def test_calendar_influence(self):
        r = d.contrast(np.array([-1.,2.,-3.]),[0,1,2,4,5],[0,1,3],lambda t:t-1)
        self.assertEqual(r['leave_month'],[-3.,.5])
        self.assertEqual(r['leave_with_base'],[-3.,.5])
        self.assertFalse(r['stable'])

    def test_variogram(self):
        a = np.array([[1.,-1.],[3.,-2.]])
        self.assertEqual(d.variogram(np.array([a]),a),0)
        self.assertEqual(d.variogram(np.zeros((1,2,2)),a),4+9+16+1)
