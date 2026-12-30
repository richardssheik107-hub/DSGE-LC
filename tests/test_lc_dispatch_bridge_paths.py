"""Calendar and market tests; the most favorable branch is never a policy."""
from itertools import product
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_bridge_paths as m


class SameCalendar(TestCase):
    def test_suffix(self):
        for n,p in ((4096,64),(512,64),(512,512)):
            x,y = m.paired(np.arange(n),np.arange(p))
            np.testing.assert_array_equal(x%p,y)
            np.testing.assert_array_equal(np.bincount(y),np.full(p,n//p))
        with self.assertRaises(ValueError):
            m.paired(np.arange(64),np.arange(512))

    def test_own_denominator(self):
        old = np.array([[1.,2.],[3.,6.]])
        new = 10.*old
        np.testing.assert_allclose(np.diff(np.log(old)),np.diff(np.log(new)))
        self.assertGreater(abs(np.log(new[0,1]/old[0,0])-np.log(new[0,1]/new[0,0])),1.)

    def test_one_missing_mark_is_not_a_joint_hit(self):
        x = np.ones((64,6))
        x[:,5] = np.nan
        a = m.outcomes(x,np.ones(6))
        self.assertNotIn('both',a)
        self.assertTrue(a['near'].all())
        x[0,5] = 1.
        with self.assertRaises(ValueError):
            m.outcomes(x,np.ones(6))

    def test_closest_different_addresses(self):
        x = np.ones((64,6))
        x[:32,:3] += .05
        x[32:,4:] -= .02
        s = m.outcomes(x,np.ones(6))
        self.assertTrue(s['both'].any() and s['core'].any())
        self.assertFalse(s['all6'].any() or s['stock_strip'].any())

    def test_shared_calendar_upper(self):
        x = np.zeros((64,6))
        x[:,0] = np.arange(64)%8
        a = x[:,0]
        b = 1.-(np.arange(512)//8)%8
        z = m.variation([a,b],[1.,8.],['2024-12','2025-01'])
        all_sd = max(abs(a[i*8+j]-b[i*64+j*8+k])/2 for i,j,k in product(range(8),repeat=3))
        self.assertLessEqual(all_sd,z['upper']+1.e-12)
        self.assertLessEqual(z['upper'],z['independent']+1.e-12)

    def test_dates(self):
        self.assertEqual([len(x) for x in m.groups().values()],[20,18,1,1,4,5])
        self.assertNotIn('2025-04',m.first+m.last)
        self.assertNotIn('2025-05',m.last)
        self.assertEqual(m.last[-1],'2026-06')

    def test_signed(self):
        m.verify(m.read(m.PUBLIC))
