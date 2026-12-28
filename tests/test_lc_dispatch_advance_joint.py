"""Synthetic tests of the announced and surprise contrasts in #665."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_advance_joint as joint


COL = {name: j for j, name in enumerate(joint.KEYS)}
PRICE = ('logspot', 'logbasis', 'prev_logspot', 'prev_logbasis')


def price_paths():
    exceptional = ((.5, .125, .125, -.25), (-.25, .25, -.5, .125))
    regular = ((-.125, .25, .0625, -.125), (.4375, -.125, .25, .0625))
    out = []
    for month in range(22):
        groups = 64 if month == 0 else 8
        low, high = exceptional if month == 0 else regular
        block = np.zeros((groups, 8, len(COL)))
        for j, (key, lo, hi) in enumerate(zip(PRICE, low, high, strict=True)):
            # Parent groups and child order both vary, with zero within-sign mean.
            offset = .03125*(np.arange(groups) % 2*2-1)[:, None] + .015625*np.array([-3, -1, 1, 3])
            block[:, :4, COL[key]] = lo + offset
            block[:, 4:, COL[key]] = hi - offset
        out.append(block.reshape(-1, len(COL)))
    return out, exceptional, regular


def physical(month, factor):
    """Use one original parent output per address for every physical contrast."""
    n = 512 if month == 0 else 64
    parent_q = 2. + np.arange(n) % 5
    s = factor/parent_q
    out = np.zeros((n, len(COL)))
    for column, weight in (('q', 8), ('gate', 5), ('flex', 2),
                           ('picked', 3), ('stock_change', 1), ('loss', 2)):
        out[:, COL[column]] = weight*s
    return out, s


class AdvanceJointTests(unittest.TestCase):
    def test_impact_equal_months_and_both_demand_halves(self):
        series, exceptional, regular = price_paths()
        result = joint.impact(series)
        first = np.asarray(exceptional)
        rest = np.asarray(regular)
        for name, i in (('low', 0), ('high', 1), ('all', None)):
            with self.subTest(demand=name):
                a, b = (first.mean(0), rest.mean(0)) if i is None else (first[i], rest[i])
                p, basis, prev, prev_basis = (a+21*b)/22
                mean = result[name]['mean']
                np.testing.assert_allclose([mean[key] for key in PRICE], [p, basis, prev, prev_basis],
                                           rtol=0., atol=1.e-14)
                pooled = (8*a+21*b)/29
                self.assertNotAlmostEqual(mean['logspot'], pooled[0])
                for key, first_sign, later_sign in zip(PRICE, a, b, strict=True):
                    expected = int(first_sign > joint.EPS)+21*int(later_sign > joint.EPS)
                    self.assertEqual(result[name]['positive'][key], expected)
                    expected = int(first_sign < -joint.EPS)+21*int(later_sign < -joint.EPS)
                    self.assertEqual(result[name]['negative'][key], expected)
                prices = result[name]['prices']
                self.assertAlmostEqual(prices['spot_growth'], p-prev)
                self.assertAlmostEqual(prices['futures_level'], p+basis)
                self.assertAlmostEqual(prices['prev_futures_level'], prev+prev_basis)
                self.assertAlmostEqual(prices['futures_growth'], (p+basis)-(prev+prev_basis))
                self.assertNotAlmostEqual(prices['futures_growth'], prices['futures_level'])

    def test_surprise_uses_original_parent_and_difference_keeps_paired_unit(self):
        announced, sudden, expected = [], [], []
        for month in range(22):
            a, units = physical(month, 3.)
            s, _ = physical(month, 1.)
            d, _ = physical(month, 2.)
            s[:, COL['logspot']] = .125
            a[:, COL['logspot']] = .375
            a[:, COL['prev_logspot']] = .5
            a[:, COL['prev_c']] = units
            d[:, COL['logspot']] = .25
            d[:, COL['prev_logspot']] = .5
            d[:, COL['prev_c']] = units
            announced.append(a)
            sudden.append(s[:, :len(joint.joint.KEYS)])
            expected.append(d)

        augmented = joint.surprise({'change': sudden})
        self.assertEqual(len(augmented), 22)
        for old, new in zip(sudden, augmented, strict=True):
            np.testing.assert_array_equal(new[:, :old.shape[1]], old)
            np.testing.assert_array_equal(new[:, old.shape[1]:], 0.)
        delta = joint.difference(announced, augmented)
        for observed, wanted in zip(delta, expected, strict=True):
            np.testing.assert_allclose(observed, wanted, atol=1.e-14, rtol=0.)

        total, extra, surprise = map(joint.impact, (announced, delta, augmented))
        joint.reconcile(total, extra, surprise)
        for result, (level, growth) in ((total, (.375, -.125)), (extra, (.25, -.25)),
                                        (surprise, (.125, .125))):
            self.assertAlmostEqual(result['all']['mean']['logspot'], level)
            self.assertAlmostEqual(result['all']['prices']['spot_growth'], growth)

        incorrect = deepcopy(extra)
        incorrect['high']['mean']['prev_c'] += .05
        with self.assertRaisesRegex(ValueError, 'Paired level'):
            joint.reconcile(total, incorrect, surprise)

        for item in ('picked', 'loss'):
            with self.subTest(ledger_term=item):
                broken_total, broken_extra = deepcopy(total), deepcopy(extra)
                for record in (broken_total, broken_extra):
                    record['low']['mean'][item] += .05
                with self.assertRaisesRegex(ValueError, 'factory flow'):
                    joint.reconcile(broken_total, broken_extra, surprise)

    def test_incomplete_or_mismatched_support_is_rejected(self):
        series, _, _ = price_paths()
        with self.assertRaisesRegex(ValueError, 'response per address'):
            joint.impact(series[:-1])
        with self.assertRaisesRegex(ValueError, 'Identical original addresses'):
            joint.difference(series, [series[1], *series[1:]])
        with self.assertRaisesRegex(ValueError, 'Identical original addresses'):
            joint.difference(series, series[:-1])
        series[3][0, COL['prev_q']] = np.inf
        with self.assertRaisesRegex(ValueError, 'response per address'):
            joint.impact(series)


if __name__ == '__main__':
    unittest.main()
