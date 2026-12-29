"""Synthetic fixed-direction checks, with no private trees or pool creation."""
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_child_transport as c


class ChildTransport(unittest.TestCase):
    def test_inherited_derivative_only(self):
        h = np.array([[[1.,2.],[3.,4.]],[[2.,0.],[-1.,1.]]])
        x = np.array([[2.,5.],[4.,1.]])
        v = np.array([[4.,1.],[6.,3.]])
        np.testing.assert_array_equal(c.transfer(h,v,x,x),v)
        a = c.transfer(h,v,x,x+np.array([[1.,-1.],[2.,1.]]))
        np.testing.assert_array_equal(a,[[3.,0.],[10.,2.]])
        with self.assertRaises(ValueError):
            c.transfer(h,v,x,x[:1])

    def test_cash_separate_from_peak(self):
        a = dict(transport=dict(peak=.002),ledgers=[dict(resources=0.)],
                 checks=[dict(bad=[],margin_failure=False,passed=False,cash=0.,constraint=0.)])
        self.assertEqual(c.classify(a,.03),'unresolved')
        self.assertEqual(c.classify(a,.001),'exclude_transport')
        a['ledgers'][0]['resources'] = np.nextafter(c.TOL,1.)
        self.assertEqual(c.classify(a,.03),'exclude_transport')
        a['ledgers'][0]['resources'] = c.TOL
        a['checks'][0]['margin_failure'] = True
        self.assertEqual(c.classify(a,.03),'exclude_transport')
        a['checks'][0].update(margin_failure=False,passed=True)
        a['transport']['peak'] = 0.
        self.assertEqual(c.classify(a,.03),'child_only')
        self.assertEqual(c.classify(dict(error='FloatingPointError'),.03),'failed_evaluation')

    def test_depth_and_units(self):
        data = dict(raw=[0.]*7,scaled=[0.,.001,0.,0.,0.,0.,.1],peak=.1,salt=.001)
        c.verify_profile(data)
        with self.assertRaises(ValueError):
            c.verify_profile(dict(data,raw=data['raw'][:-1]))
        with self.assertRaises(ValueError):
            c.verify_profile(dict(data,salt=.1))
        with self.assertRaises(ValueError):
            c.verify_profile(dict(data,peak=.001))

    def test_complete_layout(self):
        self.assertEqual(c.SHARED,2288890520)
        self.assertEqual(c.guard.BRANCHES,599184)
        self.assertEqual(sum(c.SIZES),299593)
        self.assertEqual(c.CHILD,3)


if __name__=='__main__':
    unittest.main()
