from decimal import Decimal as D
import unittest

from scripts.lc_evidence import delivery_offsite as offsite


class DeliveryOffsiteTests(unittest.TestCase):
    def test_five_unmeasured_days_inside_five_week_span(self):
        self.assertEqual(offsite.days(offsite.START, offsite.END), 35)
        self.assertEqual(offsite.days(offsite.START, offsite.CALENDAR_START), 5)
        self.assertEqual(offsite.days(offsite.CALENDAR_START, offsite.END), 30)

    def test_recovered_week_uses_signed_changes(self):
        item = dict(fields=dict(total=45, refinery=8, trader=12, material_terminal=25),
                    changes=dict(total=-7, refinery=1, trader=-3, material_terminal=-5))
        observed_date, inferred = offsite.previous_week('2026-08-05', item)
        self.assertEqual(observed_date, '2026-07-29')
        self.assertEqual(inferred, dict(total=52, refinery=7, trader=15, material_terminal=30))

    def test_outside_display_precision_adds_both_sectors(self):
        item = dict(fields=dict(total=45, refinery=8, trader=12, material_terminal=25))
        self.assertEqual(offsite.outside_band(item, 1), (D(36), D(38)))
        self.assertEqual(offsite.outside_band(item, 4), (D(33), D(41)))

    def test_positive_required_change_means_extra_inventory_on_august_31(self):
        gap, existing_drawdown = (D(12), D(14)), (D(7), D(9))
        self.assertEqual(offsite.stub_requirement(gap, existing_drawdown, verify=True), (D(3), D(7)))
        self.assertEqual(offsite.stub_requirement(existing_drawdown, gap, verify=True), (D(-7), D(-3)))
        self.assertEqual(offsite.stub_requirement(gap, gap, verify=True), (D(-2), D(2)))

    def test_design_is_frozen(self):
        self.assertEqual(offsite.digest(offsite.DESIGN, True), offsite.PLAN_HASH)


if __name__ == '__main__':
    unittest.main()

