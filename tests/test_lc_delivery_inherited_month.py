"""Synthetic sign, delay and sample checks for #523."""

import unittest

import numpy as np

from scripts.lc_evidence import delivery_inherited_month as inherited


def values(p, q, i, n=64):
    return np.tile([p, q, i, .1], (n, 1))


def observation():
    return dict(spot=.1, primary=.2, steel=-.2, stock=-.3, basis=.1)


def case(opening, layer, outcomes):
    return dict(opening=opening, layer=layer, changes=outcomes)


class DeliveryInheritedMonth(unittest.TestCase):
    def test_calendar_separates_natural_gaps_duplicate_and_delay_jump(self):
        schedule = inherited.targets()
        self.assertEqual(sum(x['kind'] == 'ordinary' for x in schedule.values()), 18)
        self.assertEqual(schedule['2026-03'], dict(previous='2026-02', kind='same_opening'))
        self.assertEqual(schedule['2026-04'], dict(previous='2026-03', kind='delayed_jump'))
        self.assertEqual(schedule['2025-05'], dict(previous='2025-04', kind='previous_not_registered'))
        self.assertEqual(schedule['2024-08'], dict(previous='2024-07', kind='previous_not_registered'))

    def test_mean_quadrant_does_not_supply_a_joint_branch(self):
        y = np.asarray([[4., -1., -2., .1], [-1., 4., -.2, -.1],
                        [-1., -1., 1., 0.], [-1., -1., 1., 0.]])
        a = inherited.comparison(y, [.1, .1, -.2, 0.])
        self.assertTrue(a['mean_match']['joint'])
        self.assertTrue(a['support']['spot'])
        self.assertTrue(a['support']['output'])
        self.assertFalse(a['support']['price_output'])
        self.assertFalse(a['support']['joint'])
        self.assertEqual(a['destocking'], .5)
        self.assertEqual(a['mean_direction']['basis'], 'tie')

    def test_date_averages_do_not_merge_unequal_branch_populations(self):
        actual = {'2025-01': observation(), '2025-02': observation()}
        ledger = {}
        for date, series in zip(actual, (values(.1, .2, -.1, 64), values(.1, .2, .1, 512)), strict=True):
            arm = inherited.arm(case('2024-10', 0, [series]), 0, actual, date)
            ledger[date] = dict(kind='ordinary', reset=arm, inherited=arm,
                                reset_missing=None, inherited_missing=None)
        total = inherited.summarize(ledger)['ordinary']
        self.assertEqual(total['paired'], 2)
        for scope in inherited.OUTPUTS:
            reset = total['outputs'][scope]['reset']
            self.assertEqual(reset['unconditional_destocking'], .5)
            self.assertEqual(reset['mean_price_output']['up_up'], 2)
            self.assertEqual(total['outputs'][scope]['branch_support_transition']['stock']['both'], 1)

    def test_overlap_is_exact_and_delay_jump_does_not_use_the_regular_stratum(self):
        donor = case('2025-12', 0, [values(.1, .2, -.1), values(.2, .4, -.3, 512)])
        reset = case('2025-12', 1, [donor['changes'][1].copy()])
        inherited.check_overlap('same_opening', donor, reset, dict(layer=2))
        reset['changes'][0][0, 2] += .0001
        with self.assertRaisesRegex(ValueError, 'Identical source'):
            inherited.check_overlap('same_opening', donor, reset, dict(layer=2))
        march = case('2025-12', 1, [values(.1, .2, -.1, 512), values(.2, .4, -.3, 4096)])
        april = case('2026-02', 0, [values(.1, .2, -.1)])
        inherited.check_overlap('delayed_jump', march, april, dict(layer=3))
        with self.assertRaisesRegex(ValueError, 'Distinct|dated reset'):
            inherited.check_overlap('ordinary', march, april, dict(layer=3))
        with self.assertRaisesRegex(ValueError, 'terminal'):
            inherited.check_overlap('delayed_jump', march, april, dict(layer=4))

    def test_inherited_support_is_kept_if_the_target_reset_is_missing(self):
        y = values(.1, .2, -.1)
        earlier = case('2024-06', 0, [y, values(.1, .2, -.1, 512)])
        result = inherited.analyze(
            {'2024-08': earlier}, {'2024-09': 'missing_pair'}, {'2024-09': observation()}, {},
            {'2024-09': dict(previous='2024-08', kind='ordinary')},
        )
        row = result['2024-09']
        self.assertEqual(row['reset_missing'], 'missing_pair')
        self.assertIsNone(row['inherited_missing'])
        self.assertIsNone(row['reset'])
        self.assertEqual(row['inherited']['outputs']['primary']['branches'], 512)
        self.assertEqual(inherited.summarize(result)['ordinary']['paired'], 0)

    def test_delayed_donor_cannot_advance_to_terminal_decisions(self):
        with self.assertRaisesRegex(ValueError, 'terminal'):
            inherited.sequences.branches(None, None, None, '2026-03', None, 3)


if __name__ == '__main__':
    unittest.main()
