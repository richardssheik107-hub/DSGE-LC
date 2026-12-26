from decimal import Decimal as D
import unittest

from scripts.lc_evidence import delivery_trade as trade


class DeliveryTradeTests(unittest.TestCase):
    def test_printed_units_and_half_steps(self):
        self.assertEqual(trade.amount('12.34', '万吨'), (D(123400), D(50)))
        self.assertEqual(trade.amount('1,234', '吨'), (D(1234), D('.5')))

    def test_smm_single_month_separate_flows_exclude_other_products(self):
        text = ('1月中国进口碳酸锂123吨。1月中国出口碳酸锂3吨。'
                '1-2月中国累计进口碳酸锂345吨。2月中国进口硫酸锂81吨。'
                '2月中国进口碳酸锂222吨。2月中国出口碳酸锂4吨。')
        self.assertEqual(trade.smm_amount(text, '2026-01', 'M'), (D(123), D('.5')))
        self.assertEqual(trade.smm_amount(text, '2026-02', 'X'), (D(4), D('.5')))
        with self.assertRaises(ValueError):
            trade.smm_amount(text, '2026-03', 'M')

    def test_coarsest_and_combined_publishers_do_not_fit_center(self):
        a, b = (D(96), D('.5')), (D(100), D(5))
        self.assertTrue(trade.compatible(a, b))
        self.assertEqual(trade.trade_band(a, b, 1), (D(91), D(101)))
        self.assertEqual(trade.trade_band(a, b, 1, True), (D(91), D(105)))
        self.assertEqual(trade.trade_band(a, b, 4, True), (D(76), D(120)))

    def test_signed_remainder_and_absolute_gap_checks_are_distinct(self):
        for t in ('2026-07', '2026-09'):
            tapes = {t: {'bridge': (D(45), D(47))}}
            main = {t: {'flows': {'M': (D(180), D('.5')), 'X': (D(20), D('.5'))}}}
            a = trade.compare(main, {}, tapes, 1)
            b = trade.compare(main, {}, tapes, 1, verify=True)
            self.assertEqual(a, b)
            self.assertEqual(a[0]['remainder'], 'negative')
            self.assertEqual(a[0]['absolute_gap'], 'negative')

    def test_registered_date_and_availability_scope(self):
        self.assertEqual(trade.digest(trade.DESIGN, True), trade.PLAN_HASH)
        self.assertEqual(len(trade.KEYS), 6)
        self.assertEqual(trade.PLAN['strict_direct']['response']['datasets'], 0)
        self.assertEqual(trade.PLAN['strict_direct']['control']['datasets'], 1)


if __name__ == '__main__':
    unittest.main()

