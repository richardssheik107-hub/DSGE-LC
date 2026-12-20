"""Disclosure-based checks. No private files, network or model state required."""
import copy
import unittest

from scripts.lc_evidence import order_cycle as oc


class TestOrderCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = oc.read(oc.OUT)
        cls.x = oc.validate(cls.record)

    def test_balances_and_midyear_split(self):
        table = {x['period']: x for x in self.x['raw']}
        for x in table.values():
            self.assertLessEqual(abs(x['quantity_discrepancy']), .0100001)
            self.assertLessEqual(abs(x['value_discrepancy']), .0100001)
            self.assertAlmostEqual(x['gap'], x['opening_part']+x['closing_part']+x['rounding'])
        for k in ('received_t','issued_t'):
            self.assertAlmostEqual(table['2023H1'][k]+table['2023H2'][k],table['2023'][k])
        self.assertAlmostEqual(table['2023H1']['gap'],6.081394229)
        self.assertLess(self.x['comparison']['receipt_change'],0)
        self.assertGreater(self.x['comparison']['issue_change'],0)

    def test_joint_bounds_and_specific_vintage(self):
        b = {x['period']: x for x in self.x['lower']}
        self.assertAlmostEqual(b['2023H1']['minimum_old_in_issues_t'],153.625-132.005)
        self.assertGreater(b['2023H1']['fraction_old_lower'],.1407)
        self.assertAlmostEqual(b['2023H2']['minimum_new_in_closing_t'],21.285-11.135)
        self.assertAlmostEqual(b['2021']['min_received_here_issued_later_by_2023H1'],
                               312.215-259.685-11.135)
        self.assertIsNone(b['2023H2']['min_received_here_issued_later_by_2023H1'])

    def test_incompatible_ledger_and_price_rejected(self):
        for col in (4,5,8,9):
            plan = copy.deepcopy(oc.PLAN)
            plan['ledger']['2023H1'][col] += 1
            with self.assertRaisesRegex(ValueError,'inconsistent'):
                oc.ledger_bounds(plan)
        plan = copy.deepcopy(oc.PLAN)
        plan['ledger']['2023'][0] += .01
        with self.assertRaisesRegex(ValueError,'openings'):
            oc.ledger_rows(plan)

    def test_wip_windows_not_summed(self):
        c = {x['period']: x for x in self.x['completed']}
        self.assertAlmostEqual(c['2023H1']['minimum_inherited_converted_LC'],22.61)
        self.assertAlmostEqual(c['2023H1']['minimum_prior_LC'],44.24)
        self.assertAlmostEqual(c['2022_to_2023H1']['minimum_prior_LC'],105.39)
        self.assertEqual(c['2023H2']['minimum_inherited_converted_LC'],0)

    def test_order_coverage_and_unexplained_flows(self):
        self.assertAlmostEqual(self.x['comparison']['covered_diff'],312.37)
        self.assertAlmostEqual(self.x['comparison']['uncovered_diff'],3.06)
        for row in self.x['orders']:
            self.assertAlmostEqual(row['stock_and_dispatched'],row['covered']+row['uncovered'])
        liquid = {row['period']: row for row in self.x['liquid']}
        self.assertAlmostEqual(liquid['2023H2']['unexplained'],130.67)
        self.assertAlmostEqual(liquid['2023']['unexplained'],
                               liquid['2023H1']['unexplained']+liquid['2023H2']['unexplained'])

    def test_calendar_and_vintage_break(self):
        self.assertEqual([(z['min_calendar_gap'],z['max_calendar_gap']) for z in self.x['timing']],
                         [(1,3),(2,4)])
        self.assertAlmostEqual(self.x['overlap']['util_pct_point_diff'],18.08)
        self.assertAlmostEqual(self.x['overlap']['unresolved_wan_low'],8982.475-450.005*19.895)
        self.assertGreater(self.x['overlap']['unresolved_wan_low'],29.62)

    def test_bad_record_fails(self):
        record = copy.deepcopy(self.record)
        record['archive']['pdf'] = 6
        with self.assertRaises(ValueError):
            oc.validate(record)
        record = copy.deepcopy(self.record)
        record['results']['raw'][0]['gap'] = 0.
        with self.assertRaises(ValueError):
            oc.validate(record)


if __name__=='__main__':
    unittest.main()
