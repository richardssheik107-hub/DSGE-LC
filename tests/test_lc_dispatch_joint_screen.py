"""One common branch must pass every requested comparison."""
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_joint_screen as joint


class MarketScreenTests(unittest.TestCase):
    def test_cannot_combine_success_on_different_branches(self):
        y = np.array([[.2,.3,-.4],[.2,-.3,.4],[-.2,.3,.4]])
        z = joint.masks(y,np.array([.2,.3,.4]),np.array([False,True,True]))
        self.assertEqual(z[:,0,:].any(0).tolist(),[True]*7+[False])
        self.assertFalse(z[:,1,3].any())
        self.assertTrue(z[:,3,5].any())
        self.assertFalse(z[:,:,7].any())

    def test_band_does_not_cover_wrong_signs(self):
        y = np.array([[.01,.002,0.],[-.001,.3,0.],[.02,.002,.001]])
        z = joint.masks(y,np.array([.001,.002,0.]),np.ones(3,dtype=bool))
        self.assertTrue(z[0,3,7])
        self.assertFalse(z[1,2,1])
        self.assertTrue(z[1,0,2])
        self.assertFalse(z[1,2,2])
        self.assertFalse(z[2,0,4])
        self.assertFalse(z[2,3,1])

    def test_rejects_spurious_extra_coverage_and_nondyadic_weights(self):
        z = joint.masks(np.array([[.4,.2,.3],[-.4,.2,.3]]),
                        np.array([.4,.2,.3]),np.array([False,True]))
        data = dict(support=z.any(0).astype(int),mass=z.mean(0))
        joint.validate(data,1)
        for name,idx,change in [('mass',(0,1),.333),('support',(1,7),1),
                                ('support',(0,0),0),('mass',(3,0),1.)]:
            modified = {k:v.copy() for k,v in data.items()}
            modified[name][idx] = change
            with self.assertRaises(ValueError):
                joint.validate(modified,1)

    def test_schema(self):
        with self.assertRaises(ValueError):
            joint.masks(np.ones((2,4)),np.ones(3),np.ones(2,dtype=bool))
