"""Synthetic display precision, dated links and cost/profit identity checks."""

from datetime import date
from fractions import Fraction
import json
import unittest

from scripts.lc_evidence import dispatch_cost_clock as clock
from scripts.lc_evidence.delivery_history_release import validate_counts


def pair(sc_cost, sc_profit, mica_cost, mica_profit):
    return tuple(tuple(clock._amount(x) for x in route)
                 for route in ((sc_cost, sc_profit), (mica_cost, mica_profit)))


class CostClockTests(unittest.TestCase):
    def test_same_sale_at_exact_rounding_boundary_with_negative_profit(self):
        coarse = clock._same_day(pair('101', '-4', '100', '-5'))
        fine = clock._same_day(pair('101.00', '-4.00', '100.00', '-5.00'))
        self.assertEqual(coarse['revenue_gap'], clock.Interval(Fraction(2), Fraction(2)))
        self.assertEqual(coarse['revenue_gap'].sign, 0)
        self.assertEqual(fine['revenue_gap'].sign, 1)
        self.assertEqual(fine['profit_gap'].sign, 1)

    def test_equal_price_changes_need_not_mean_equal_price_levels(self):
        before = pair('100.00', '10.00', '90.00', '5.00')
        after = pair('104.00', '12.00', '92.00', '9.00')
        old, new = map(clock._same_day, (before, after))
        delta = clock._change(before, after)
        self.assertEqual([old['revenue_gap'].sign, new['revenue_gap'].sign], [1, 1])
        self.assertEqual(delta['spread']['revenue'].middle, 0)
        self.assertEqual(delta['sc']['cost'].middle, 4)
        self.assertEqual(delta['sc']['revenue'].middle, 6)
        self.assertEqual(delta['sc']['minus_profit'].middle, -2)
        for result in delta.values():
            self.assertEqual(result['cost'].middle, result['revenue'].middle + result['minus_profit'].middle)
        out = clock._screens([old, new], [delta])
        self.assertEqual(out['same_day']['same_sale_compatible'], 0)
        self.assertEqual(out['seven_day']['common_revenue_change_compatible'], 1)
        self.assertEqual(out['seven_day']['sc']['cost_and_margin_only_opposite'], 1)

    def test_strict_seven_day_links_and_incremental_coverage_are_separate(self):
        old = pair('100.00', '-2.00', '98.00', '0.00')
        new = pair('102.00', '-1.00', '97.00', '-1.00')
        prior = {date(2025, 8, 1): old, date(2025, 8, 8): new}
        expanded = {**prior, date(2025, 8, 15): old, date(2025, 8, 26): new}
        counts, details = clock._score(prior, expanded)
        self.assertEqual([z['same_day']['pairs'] for z in counts.values()], [2, 4, 2])
        self.assertEqual([z['seven_day']['pairs'] for z in counts.values()], [1, 2, 1])
        self.assertEqual(set(details['seven_day']), {'2025-08-08', '2025-08-15'})
        self.assertEqual(details['seven_day']['2025-08-08']['previous'], 1)
        self.assertEqual(details['seven_day']['2025-08-15']['previous'], 0)
        validate_counts(counts)
        public = json.dumps(counts)
        self.assertNotIn('2025-08', public)
        self.assertNotIn('101.00', public)

    def test_precision_keeps_coarser_verified_source_and_checks_numeric_identity(self):
        date_label = '2025-08-01'
        published = '2025-08-02 10:00'
        article = {'统计日': date_label, '工艺': '锂辉石', '成本元每吨': '100.00', '利润元每吨': '-2.0',
                   '频率': '周', '发布时点': published, '证据': '仅页面摘要，待核'}
        old = dict(articles={'s': article}, selected={}, pairs={})
        newer = {**article, '证据': '已核对登录正文'}
        new = dict(articles={'s': newer}, selected={('s', '成本元每吨'): None}, pairs={})
        original = dict(day=date_label, published=published, route='sc', body='0', cost='100', profit='-2.0',
                        cost_half='0.5', profit_half='0.05')
        body = {('s', '成本元每吨'): clock._amount('100.005')}
        with self.assertRaisesRegex(ValueError, 'Matched reviewed amount'):
            clock._precision(old, new, {'s': original}, {}, body)
        body = {('s', '成本元每吨'): clock._amount('100.000'), ('s', '利润元每吨'): clock._amount('-2.00')}
        precision = clock._precision(old, new, {'s': original}, {}, body)
        self.assertEqual(precision[('s', '成本元每吨')].half, Fraction(1, 2))
        self.assertEqual(precision[('s', '利润元每吨')].half, Fraction(1, 20))


if __name__ == '__main__':
    unittest.main()
