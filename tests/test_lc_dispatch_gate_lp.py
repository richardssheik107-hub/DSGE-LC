import math
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_gate_lp as lp


def signed(arm):
    c1, c2, new = .8, .6, .9
    due = .75 * c1 + .25 * c2
    advance = .25 * due / .99
    reserve = .25 * (.75 * new + .25 * c1) / .99
    prior_held, held = .09375 * c2, .09375 * c1
    b = .25 + advance + prior_held
    stock = .19 + reserve + held
    q = 1.17
    move = .1 if arm in ('S', 'A') else 0.
    picked = .99 * advance + .75 * due - move - held + .99 * prior_held
    gate = q + .99 * b - stock
    return np.array([b, b - prior_held, .25 + advance / 2, .25,
                     stock, stock - held, .19 + reserve / 2, .19,
                     b, gate, picked, gate - picked, q, stock, .01 * b])


def target(row, q, stock):
    return [0., math.log(q), math.log(stock / row[8]), 0.]


class GateLPTests(unittest.TestCase):
    def test_signed_steady_choices_survive_all_modes_on_their_own_ledger(self):
        for arm in ('D', 'S', 'A', 'A0'):
            row = signed(arm)
            y = target(row, row[12], row[13])
            for mode in ('rights', 'exercise', 'booked'):
                with self.subTest(arm=arm, mode=mode):
                    result = lp.verify(row, y, arm, mode)
                    self.assertTrue(result['feasible'] and result['fixed'])
                    self.assertLess(result['lo'], 0.)
                    self.assertGreater(result['hi'], 0.)
                    self.assertLessEqual(result['error'], lp.ENDPOINT_TOL)

    def test_rights_can_enable_a_cut_in_unmade_production(self):
        for arm in ('D', 'S', 'A', 'A0'):
            row = signed(arm)
            y = target(row, .50, .15)
            expected = (True, False, False) if arm in ('S', 'A') else (False, False, False)
            for mode, feasible in zip(('rights', 'exercise', 'booked'), expected, strict=True):
                with self.subTest(arm=arm, mode=mode):
                    result = lp.verify(row, y, arm, mode)
                    self.assertEqual(result['feasible'], feasible)

    def test_booked_order_uses_the_signed_reserve_and_allows_zero_free_stock(self):
        row = signed('S')
        low_stock = target(row, 1.1, .20)
        self.assertTrue(lp.verify(row, low_stock, 'S', 'rights')['feasible'])
        self.assertTrue(lp.verify(row, low_stock, 'S', 'exercise')['feasible'])
        self.assertFalse(lp.verify(row, low_stock, 'S', 'booked')['feasible'])

        floor = row[13] - row[7]
        at_floor = target(row, 1.1, floor)
        result = lp.verify(row[None], at_floor, 'S', 'booked')
        self.assertTrue(result['upper_closed'])
        upper = math.exp(at_floor[1] + .01) + .99 * row[8] - floor - row[9]
        self.assertAlmostEqual(result['hi'], upper, places=12)

    def test_open_directions_and_strict_closure_are_distinct(self):
        row = signed('S')
        result = lp.verify(row, [0., 2.e-10, -2.e-10, 0.], 'S', 'rights')
        self.assertTrue(result['feasible'])
        self.assertFalse(result['lower_closed'])
        self.assertTrue(result['upper_closed'])
        self.assertLessEqual(result['margins']['lower'], lp.STRICT_TOL)

        row = signed('D')
        q_floor = .75 * (.75 * .8 + .25 * .6) + .25 * .25 * .8 / .99
        y = [0., math.log(q_floor) - .01, math.log(.18 / row[8]), 0.]
        boundary = lp.solve(row, y, 'D', 'rights')
        self.assertFalse(boundary['feasible'])
        self.assertIsNone(boundary['lo'])
        self.assertLessEqual(boundary['margins']['feasible'], lp.STRICT_TOL)

    def test_rejects_unpaired_titles_ledger_and_deferral(self):
        row = signed('S')
        y = target(row, row[12], row[13])
        with self.assertRaises(ValueError):
            lp.solve(row, y, 'D', 'exercise')
        for index in (2, 4, 10, 14):
            bad = row.copy()
            bad[index] += .02
            with self.subTest(index=index), self.assertRaises(ValueError):
                lp.solve(bad, y, 'S', 'rights')

    def test_analytic_comparison_reports_a_diverging_endpoint(self):
        from unittest.mock import patch

        row = signed('S')
        y = target(row, row[12], row[13])
        payload = lp.cohort.bounds(row[None], np.asarray(y), 'S', 'exercise')
        payload['hi'] += .001
        with patch.object(lp.cohort, 'bounds', return_value=payload):
            with self.assertRaisesRegex(ValueError, 'endpoints must agree'):
                lp.verify(row, y, 'S', 'exercise')
