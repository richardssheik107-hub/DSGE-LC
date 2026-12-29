import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_projection as q


class ProjectionTests(unittest.TestCase):
    def test_joint_exclusion(self):
        g = np.array([[1.,1.],[-1.,-1.]])
        ok,why,gap = q.margin(g,np.array([-.4,.2]))
        self.assertFalse(ok)
        self.assertEqual(why,'mixed')
        self.assertAlmostEqual(gap,.1)

    def test_edge(self):
        g = np.array([[1.,1.],[-1.,-1.]])
        self.assertTrue(q.margin(g,np.array([-2.,2.]))[0])
        self.assertEqual(q.margin(g,np.array([-2.1,2.]))[:2],(False,'row'))

    def test_range(self):
        g = np.array([[1.,1.],[-1.,-1.]])
        r = q.extent(np.array([1.,0.]),g,np.array([1.4,-1.3]))
        np.testing.assert_allclose(r,[.3,1.],rtol=0.,atol=1.e-12)

    def test_center(self):
        z = np.array([.5,-.25])
        basis = np.arange(36.).reshape(4,9)
        f = np.ones(9)
        a,b = q.normalized(z,np.array([1.,.5]),f,basis,[0,1,3])
        np.testing.assert_allclose(a+b@np.array([.5,-.5,0.]),f)

    def test_original_signs(self):
        t = np.array([.001,-.003,.02,-.12,.004,-.03])
        a,b = q.ranges(t,np.zeros(3))
        self.assertGreater(a[3],0.)
        self.assertLess(b[4],0.)
        self.assertLess(a[7],0.)

    def test_signed(self):
        q.verify(q.read(q.PUBLIC))
