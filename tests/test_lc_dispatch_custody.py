"""Synthetic same-tonne inventory boundaries for the 2026-12-27 dispatch study."""

import unittest

from scripts.lc_evidence import dispatch_custody as c


class DispatchCustodyTests(unittest.TestCase):
    def test_same_fraction_does_not_make_excluded_tonnes_equal(self):
        # At the shared boundary each fit excludes half its protected stock,
        # but that means two tonnes in the first panel and four in the second.
        a = c.endpoint(12, 4, 10, 10)
        b = c.endpoint(14, 8, 10, 10)
        data = {'2026-05': c.Month(a, a, 0), '2026-06': c.Month(b, b, 0)}
        result = c.assess(data, {'2026-06'})
        self.assertEqual(result['change_only']['all_spells'], 1)
        self.assertEqual(result['change_and_endpoint_levels'],
                         dict(independent_months=2, complete_spells=0, all_spells=0))
        self.assertEqual(c.assess(data, set())['change_and_endpoint_levels']['all_spells'], 1)

    def test_common_excluded_tonnes_need_not_make_model_totals_equal(self):
        a = c.endpoint(12, 4, 11, 12)
        b = c.endpoint(13, 4, 11, 13)
        result = c.assess({'2026-05': c.Month(a, a, 0), '2026-06': c.Month(b, b, 0)},
                          {'2026-06'})
        self.assertEqual(result['change_and_endpoint_levels']['all_spells'], 1)
        self.assertEqual(result['also_same_physical_total']['all_spells'], 0)

    def test_reconciled_physical_boundary_can_pass_all_three(self):
        a = c.endpoint(10, 3, 9, 9)
        b = c.endpoint(12, 3, 10, 10)
        end = c.endpoint(14, 3, 12, 12)
        result = c.assess({'2026-05': c.Month(a, b, 1), '2026-06': c.Month(b, end, 2)}, {'2026-06'})
        self.assertEqual(result['also_same_physical_total'],
                         dict(independent_months=2, complete_spells=1, all_spells=1))

    def test_exact_tonne_transition_can_fail_before_adding_stock_level(self):
        a = c.endpoint(10, 0, 10, 10)
        b = c.endpoint(13, 3, 10, 10)
        short = c.endpoint(12, 2, 10, 10)
        result = c.assess({'2026-05': c.Month(a, b, 0), '2026-06': c.Month(short, short, 0)}, {'2026-06'})
        self.assertEqual(result['change_only'], dict(independent_months=2, complete_spells=0, all_spells=0))

    def test_rejects_natural_month_gap_and_incompatible_observation_levels(self):
        a = c.endpoint(10, 3, 8, 9)
        row = c.Month(a, a, 0)
        with self.assertRaisesRegex(ValueError, 'adjacent'):
            c.assess({'2026-05': row, '2026-07': row}, {'2026-07'})
        with self.assertRaisesRegex(ValueError, 'survey change'):
            c.assess({'2026-05': c.Month(a, a, 2)}, set())

    def test_does_not_accept_negative_or_excess_protected_tonnage(self):
        with self.assertRaisesRegex(ValueError, 'Protected tonnes'):
            c.endpoint(10, 11, 0, 10)
        with self.assertRaisesRegex(ValueError, 'Protected tonnes'):
            c.endpoint(10, -1, 0, 10)


if __name__ == '__main__':
    unittest.main()
