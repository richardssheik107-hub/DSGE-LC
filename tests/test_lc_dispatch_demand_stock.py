"""Synthetic plant quantities on the two demand sides of #641."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_demand_stock as stock


def fixture(with_holding):
    model = SimpleNamespace(e=.25, p=SimpleNamespace(inventory_survival=.75))
    t = SimpleNamespace(m=model)
    lo, hi = np.zeros((2, 27)), np.zeros((2, 27))
    lo[:, 18:20] = [4., 4.]
    hi[:, 18:20] = [8., 8.]
    held = float(with_holding)

    def allocated(**fields):
        return {name: np.full(2, value) for name, value in fields.items()}

    zlo = allocated(plant_stock=5. + held, held_old=held, q=10., ds=4.,
                    picked=5. - .25 * held, inv=2., earmarked=2., client=1., held=held)
    zhi = allocated(plant_stock=8. + 2. * held, held_old=2. * held, q=20., ds=7.,
                    picked=13. - .5 * held, inv=3., earmarked=3., client=2., held=2. * held)
    return t, lo, zlo, hi, zhi


class DemandStockTests(TestCase):
    def test_identity_and_both_in_native_levels(self):
        cases = {
            False: [3., 4., 10., -3., -8., 1., 2., 0.],
            True: [4., 4.75, 10., -3., -7.75, 1., 2., 1.],
        }
        for with_holding, expected in cases.items():
            with self.subTest(with_holding=with_holding):
                result, error = stock.ledger(*fixture(with_holding))
                np.testing.assert_array_equal(result, [expected, expected])
                self.assertEqual(error, 0.)

    def test_reversing_demand_sign_reverses_every_column(self):
        t, lo, zlo, hi, zhi = fixture(True)
        forward, _ = stock.ledger(t, lo, zlo, hi, zhi)
        reverse, _ = stock.ledger(t, hi, zhi, lo, zlo)
        np.testing.assert_array_equal(forward, -reverse)

    def test_common_stock_error_cannot_cancel_in_contrast(self):
        t, lo, zlo, hi, zhi = fixture(True)
        zlo['plant_stock'] += 2.e-9
        zhi['plant_stock'] += 2.e-9
        with self.assertRaisesRegex(ValueError, 'flow and composition identities'):
            stock.ledger(t, lo, zlo, hi, zhi)

    def test_small_native_error_is_returned(self):
        t, lo, zlo, hi, zhi = fixture(True)
        discrepancy = 2. ** -35
        zlo['plant_stock'] += discrepancy
        _, error = stock.ledger(t, lo, zlo, hi, zhi)
        self.assertEqual(error, discrepancy)

    def test_wrong_composition_with_correct_warehouse_flow_is_rejected(self):
        t, lo, zlo, hi, zhi = fixture(True)
        zhi['client'][1] = 0.
        with self.assertRaisesRegex(ValueError, 'flow and composition identities'):
            stock.ledger(t, lo, zlo, hi, zhi)

    def test_unmatched_and_nonfinite_inputs_are_rejected(self):
        t, lo, zlo, hi, zhi = fixture(False)
        with self.assertRaisesRegex(ValueError, 'Matched finite'):
            stock.ledger(t, lo[:1], zlo, hi, zhi)
        zhi['ds'][1] = np.inf
        with self.assertRaisesRegex(ValueError, 'One finite real'):
            stock.ledger(t, lo, zlo, hi, zhi)
