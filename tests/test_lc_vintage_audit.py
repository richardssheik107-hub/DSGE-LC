"""No downloaded or proprietary observations are required for these checks."""

from fractions import Fraction as F
from unittest import TestCase

from scripts.lc_evidence.vintage_audit import _announcement, _base_interval, _compare, _outside


def release(level, rate, book, case, half=0.5):
    return dict(first_t=level, first_mom_pct=rate, level_half_t=half, rate_half_pp=0.5,
                book_t=book, case_t=case, later_t=case)


class VintageAuditTests(TestCase):
    def test_extract_ignores_forecast_and_script(self):
        data = ("<script>1999-01-01 00:00 碳酸锂1月国内碳酸锂产量1吨，环比下降1%</script>"
                "<b>2030-02-04 13:30</b> 碳酸锂 1月国内碳酸锂产量约1.2万吨，环比-5.1%。"
                "预计2月产量为20,000吨，环比增加22%")
        self.assertEqual(_announcement(data, "2030-01"),
                         ("2030-02-04 13:30", 12000, 500, F(-51, 10), F(1, 20)))
        with self.assertRaises(ValueError):
            _announcement(data.replace("国内碳酸锂产量", "预计国内碳酸锂产量"), "2030-01")

    def test_threshold_is_not_level(self):
        record = _announcement("2030-02-01 10:00 碳酸锂1月总产量首次突破2万吨，环比增长5%", "2030-01")
        self.assertEqual(record[1:], (None, None, 5, F(1, 2)))

    def test_invalid_rate_and_closed_rounding_boundary(self):
        with self.assertRaises(ValueError):
            _base_interval(110, F(1, 2), -100, F(1, 2))
        self.assertFalse(_outside((F(100), F(110)), 99, 1))
        self.assertTrue(_outside((F(100), F(110)), 99, F(1, 2)))

    def test_rounded_tonnes_can_explain_rate_gap(self):
        cur = release(110, 11, 110, 110)
        _compare(cur, release(100, 0, 100, 100))
        self.assertTrue(cur["first_pair_rate_gap"])
        self.assertFalse(cur["implied_base_conflict"])

    def test_later_print_is_a_compatibility_check_only(self):
        cur = release(99, -10, 99, 99)
        prev = release(120, 3, 110, 110)
        _compare(cur, prev)
        self.assertTrue(cur["implied_base_conflict"])
        self.assertTrue(cur["prior_later_fits"])
        self.assertEqual(cur["first_pair_mom_pct"], -17.5)
        self.assertEqual(prev["first_t"], 120)

    def test_change_of_base_alone_reverses_sign(self):
        cur = release(100, -9, 100, 100)
        _compare(cur, release(110, 0, 90, 110))
        self.assertTrue(cur["base_only_flip"])
        cur = release(80, -27, 105, 80)
        _compare(cur, release(110, 0, 90, 110))
        self.assertTrue(cur["book_case_flip"])
        self.assertFalse(cur["base_only_flip"])

    def test_rate_only_month_and_left_censoring(self):
        cur = release(None, 2, 103, 103, None)
        _compare(cur, release(100, -1, 100, 100))
        self.assertIsNone(cur["implied_base_low_t"])
        self.assertIsNone(cur["first_pair_mom_pct"])
        self.assertEqual(cur["first_mom_pct"], 2)
        _compare(cur, {})
        self.assertIsNone(cur["book_case_flip"])
