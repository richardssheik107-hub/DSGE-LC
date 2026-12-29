"""Synthetic sibling controls for the two demand installments. No solved trees."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_split_siblings as sib


def arm(dp=.08, db=-.02, dw=.01, scale=1.):
    """Specified high-minus-low log responses for each of the 192 pairs."""
    data = np.zeros(sib.SHAPE)
    d = data.reshape(6, 8, 8, 28)
    half = np.array([-1.]*4+[1.]*4)/2.
    root = scale*(1.+np.arange(8)[:, None])
    d[..., 0] = dp*half
    d[..., 3] = db*half
    d[..., -1] = root*np.exp((dp+db)*half)
    d[..., 4] = d[..., -1]*np.expm1(dw*half)
    return data


class SiblingTests(unittest.TestCase):
    def test_expectation_crosses_at_original_spot_and_wedge(self):
        a, b = arm(), arm(.04, .06)
        summary = sib.calculate(a, b)
        for name, n, months in [('all', 192, 6), ('focus', 128, 4), ('contrast', 64, 2)]:
            row = summary[name]
            self.assertEqual(row['old_pp'], 0)
            for key in ('pairs', 'new_pp', 'gained', 'gained_high', 'turn', 'sufficient'):
                self.assertEqual(row[key], n)
            self.assertEqual(row['turn_months'], months)
            self.assertEqual(row['sufficient_months'], months)
            self.assertAlmostEqual(row['max_T_bp'], 200.)
            self.assertLess(row['max_identity_error'], 1.e-12)
        self.assertNotIn('2025-', json.dumps(summary, allow_nan=False))

    def test_smaller_spot_and_wedge_alone_both_fail_cross(self):
        # Both new arms have the same expected price response as old D.
        for b in (arm(.04, .02), arm(.08, .02, -.03)):
            row = sib.calculate(arm(), b)['all']
            self.assertEqual(row['turn'], 192)
            self.assertEqual(row['nonpositive'], 192)
            self.assertEqual(row['sufficient'], 0)
            self.assertAlmostEqual(row['max_T_bp'], -200.)

    def test_scale_and_small_positive_contrast(self):
        row = sib.calculate(arm(scale=.002), arm(.04, .04+5.e-9, scale=20.))['all']
        self.assertEqual(row['uncertain'], 192)
        self.assertEqual(row['sufficient'], 0)
        self.assertAlmostEqual(row['max_T_bp'], 5.e-5)

    def test_no_high_turn_and_existing_positive_pair(self):
        for a, b in ((arm(), arm(-.04, -.02)), (arm(.04, .06), arm(.04, .06))):
            row = sib.calculate(a, b)['all']
            self.assertEqual(row['new_pp'], 192)
            self.assertEqual(row['gained_high'], 0)
            self.assertEqual(row['turn'], 0)
            self.assertIsNone(row['max_T_bp'])

    def test_use_all_month_addresses_and_preserve_focus_mask(self):
        b = arm()
        # A common root effect creates ++ observations without a sibling turn.
        b[0, :8, 0] += 1.
        b[0, :8, 3] += 1.
        b[0, :8, -1] *= np.exp(2.)
        b[0, :8, 4] *= np.exp(2.)
        bot = sib.calculate(arm(), b)
        self.assertEqual(bot['focus']['gained'], 8)
        self.assertEqual(bot['focus']['gained_high'], 4)
        self.assertEqual(bot['contrast']['gained'], 0)
        self.assertEqual(bot['all']['turn'], 0)

    def test_reject_partial_wrong_units_nonpositive_and_reordered_rows(self):
        a = arm()
        for bad in (a[:5], a[:, :-1], a[:, :, :27], a.astype(np.float32)):
            with self.assertRaises(ValueError):
                sib.calculate(a, bad)
        for col, value in ((4, -100.), (-1, 0.), (3, np.nan), (-1, 2.)):
            b = a.copy()
            b[2, 1, col] = value
            with self.assertRaises(ValueError):
                sib.calculate(a, b)
        b = a.copy()
        b[2, [1, 8]] = b[2, [8, 1]]
        with self.assertRaisesRegex(ValueError, 'inherit'):
            sib.calculate(a, b)


if __name__ == '__main__':
    unittest.main()
