import unittest

import numpy as np

from scripts.lc_evidence import dispatch_carry_bands as bands


def ledger(opening, exercised=0.):
    c1, c2, next_order = 0.8, 1.1, 1.2
    due = 0.75*c1 + 0.25*c2
    old_paid, paid = 0.09375*c2, 0.09375*c1
    old_reserve = 0.25*due/0.99
    reserve = 0.25*(0.75*next_order + 0.25*c1)/0.99
    old_free = opening-old_paid-old_reserve
    free, flex = 0.4, 0.7
    stock = paid+reserve+free
    picked = due-paid+0.99*old_paid-exercised
    gate = picked+flex
    q = stock+gate-0.99*opening
    return [opening, old_reserve+old_free, 0.5*old_reserve+old_free, old_free,
            stock, reserve+free, 0.5*reserve+free, free,
            opening, gate, picked, flex, q, stock, 0.01*opening]


def terms(forward):
    forward = np.array(forward)
    return {key: np.full(len(forward), value) for key, value in
            (('offset', -0.2), ('slope', 0.3), ('rush', 0.4), ('shift', -0.5),
             ('gtol', 1.e-8), ('itol', 2.e-8), ('err', 3.e-11))} | {'forward': forward}


class CarryBandsTests(unittest.TestCase):
    def test_booked_order_and_pickup_floors_use_each_parent_output_unit(self):
        z = np.array([ledger(1.2, 0.1), ledger(1.4, 0.2)])
        target = np.array([0.1, np.log(0.45), np.log(0.5), 0.05])
        coefficients = terms([1.25, 1.38])
        result = bands.rows(z, target, 'A', coefficients, False)
        self.assertEqual(tuple(result), bands.FIELDS)
        self.assertTrue(all(x.shape == (2,) for x in result.values()))
        reserve = z[:, 5]-z[:, 7]
        expected_qlo = 0.75*(0.75*0.8+0.25*1.1)-np.array([0.1, 0.2])+reserve
        np.testing.assert_allclose(result['qlo'], expected_qlo)
        self.assertTrue((result['qlo'] > result['qhi']).all())
        np.testing.assert_allclose(result['slo'], 0.5*np.exp(-0.01)*z[:, 8])
        np.testing.assert_allclose(result['shi'], 0.5*np.exp(0.01)*z[:, 8])
        np.testing.assert_allclose(result['floor'], z[:, 4]-z[:, 7])
        np.testing.assert_allclose(result['cap'], 0.99*z[:, 8]-z[:, 10])
        for key in bands.FIELDS[8:]:
            np.testing.assert_array_equal(result[key], coefficients[key])

    def test_quote_intersection_uses_current_futures_on_parent_spot_scale(self):
        z = np.array([ledger(1.2), ledger(1.4)])
        target = np.array([0.1, 0.1, -0.2, 0.05])
        previous_spot = np.array([100., 250.])
        current_future = np.exp([0.155, 0.3])*previous_spot
        coefficients = terms(current_future/previous_spot)
        unquoted = bands.rows(z, target, 'D', coefficients, False)
        quoted = bands.rows(z, target, 'D', coefficients, True)
        np.testing.assert_allclose(unquoted['plo'], np.exp(0.09))
        np.testing.assert_allclose(unquoted['phi'], np.exp(0.11))
        np.testing.assert_allclose(quoted['plo'], np.exp([0.095, 0.24]))
        np.testing.assert_allclose(quoted['phi'], np.exp(0.11))
        self.assertLess(quoted['plo'][0], quoted['phi'][0])
        self.assertGreater(quoted['plo'][1], quoted['phi'][1])
        for key in set(bands.FIELDS)-{'plo', 'phi'}:
            np.testing.assert_array_equal(quoted[key], unquoted[key])

    def test_sign_boundaries_are_retained_in_the_closed_outer_band(self):
        z = np.array([ledger(1.2)])
        result = bands.rows(z, np.array([0.005, 0.005, -0.005, 0.]), 'D', terms([1.]), False)
        eps = bands.bands.EPS
        self.assertEqual(result['plo'][0], np.exp(eps))
        self.assertEqual(result['qlo'][0], np.exp(eps))
        self.assertEqual(result['shi'][0], 1.2*np.exp(-eps))
        result = bands.rows(z, np.array([0., 0.1, -0.2, 0.]), 'D', terms([1.]), True)
        self.assertEqual(result['plo'][0], np.exp(-eps))
        self.assertEqual(result['phi'][0], np.exp(eps))

    def test_refuses_bad_ledger_terms_or_quote_flag(self):
        z = np.array([ledger(1.2)])
        target = np.zeros(4)
        with self.assertRaisesRegex(ValueError, 'Aligned finite carry terms'):
            bands.rows(z, target, 'D', terms([1.]) | {'err': np.array([np.nan])}, True)
        with self.assertRaisesRegex(ValueError, 'Positive futures ratio'):
            bands.rows(z, target, 'D', terms([0.]), True)
        with self.assertRaisesRegex(ValueError, 'Registered arm'):
            bands.rows(z, target, 'D', terms([1.]), 'False')
        z[0, 9] += 0.1
        with self.assertRaisesRegex(ValueError, '#668 plant'):
            bands.rows(z, target, 'D', terms([1.]), False)


if __name__ == '__main__':
    unittest.main()
