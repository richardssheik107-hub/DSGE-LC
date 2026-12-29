"""Synthetic common-address and finite-perturbation checks for #858."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_depth as d


class Depth(unittest.TestCase):
    def test_delayed(self):
        z = np.arange(64*4).reshape(64,1,4)
        y = np.repeat(np.repeat(z,8,axis=0),2,axis=1)
        np.testing.assert_array_equal(d.prefix(y,1),z)
        y[1,0,0] += 1
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            d.prefix(y,1)

    def test_intersection(self):
        y = np.full((2,3,4),.01)
        y[0,1,3] *= -1
        x = d.contrast(y,y[::-1],np.full((3,4),.02))
        self.assertEqual(x['joint']['PB_close'],[1,1,0])
        self.assertEqual(x['joint']['P_close'],[2,2,2])
        self.assertAlmostEqual(x['peak'],.02)
        self.assertAlmostEqual(x['nearest'][0],.01)

    def test_nearest(self):
        a = np.full((8,3,4),.04)
        b = a.copy()
        b[:,2,0] = .038
        b[:,2,3] = .039
        b[:,:,2] += 10
        x = d.contrast(a,b,np.full((3,4),.01))
        self.assertAlmostEqual(x['lower'],.028)
        self.assertEqual(x['joint']['PB_direction'],[8,8,8])
        self.assertEqual(x['joint']['PB_close'],[0,0,0])

    def test_calendar(self):
        days = d.seq.calendar()
        self.assertEqual([sum(days[m]>=h for m in d.DAYS) for h in (1,2,3)],[7,6,4])

    def test_equal_dates(self):
        terms = [d.summary(np.full((n,2,4),s)) for n,s in ((8,-1.),(64,1.))]
        z = d.combine(terms)
        d.check_shift(z,(2,4))
        np.testing.assert_array_equal(z['mean'],np.zeros((2,4)))
        np.testing.assert_array_equal(z['mae'],np.ones((2,4)))

    def test_signed(self):
        a = [dict(sign=i,branches=74896,passed=True,limit=1.e-9) for i in (3,2)]
        d.gate(a,1,74896)
        a[1]['passed'] = False
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            d.gate(a,1,74896)


if __name__=='__main__':
    unittest.main()
