import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_flow_cap as cap


class FlowCap(unittest.TestCase):
    def test_shared_opening_within_address_and_date_specific_maximum(self):
        q0 = np.array([2., 4.])
        usage = np.array([[1., 2., 3.], [3., 3., 5.]])
        stock = np.tile([99., 100.], (4, 1))
        upper, ids = cap.envelope(q0, usage, 4., stock, np.array([0., 1., 2.]))
        np.testing.assert_allclose(upper, 100-.99*99+np.array([3., 5., 8.]))
        np.testing.assert_array_equal(ids, [1, 0, 0])

    def test_current_stock_and_export_signs(self):
        q0 = np.array([1.])
        usage = np.full((1, 3), 10.)
        t = np.column_stack([np.arange(10., 14.)]*2)
        a, _ = cap.envelope(q0, usage, 1., t, np.zeros(3))
        t[1] += 1.
        b, _ = cap.envelope(q0, usage, 1., t, np.array([0., 0., 1.]))
        np.testing.assert_allclose(b-a, [1., -.99, 1.])
        with self.assertRaises(ValueError):
            cap.envelope(q0*0., usage, 1., t, np.zeros(3))

    def test_rates_and_preceding_denominator(self):
        q = np.array([[98., 100.], [99., 101.], [102., 104.], [103., 105.]])
        upper = np.array([80., 90., 120.])
        out = cap.compare(q, upper, np.zeros(3))
        first = 98*99/100*np.exp(-.01)
        second = first*102/101*np.exp(-.01)
        self.assertAlmostEqual(out['relative']['observed'][1], 12/101)
        self.assertAlmostEqual(out['relative']['same_rate_all'][1], (second-90)/101)
        self.assertAlmostEqual(out['changed'][1], (second-90)/first)
        self.assertEqual(out['changed'][2], 0.)
        self.assertAlmostEqual(out['floors']['other_rate_all'][1], 98*np.exp(-.02))
        self.assertEqual(out['floors']['same_rate_first'][1], 102.)

    def test_exact_touch_is_not_exclusion(self):
        q = np.full((4, 2), 10.)
        out = cap.compare(q, np.full(3, 10.), np.zeros(3))
        self.assertEqual(out['relative']['observed'], [0., 0., 0.])
        self.assertEqual(out['changed'], [0., 0., 0.])
