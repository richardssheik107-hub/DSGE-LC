"""Separate order balances from deliveries, output, raw material and stock title."""

import unittest
from decimal import Decimal as D

from scripts.lc_evidence import firm_orders as orders
from scripts.lc_evidence.record import read


class FirmOrders(unittest.TestCase):
    def setUp(self):
        self.archive = read(orders.REPORT)
        self.x = self.archive["inputs"]
        self.y = self.archive["results"]

    def test_portable_scope_and_unknown_months(self):
        orders.validate(self.archive)
        self.assertEqual(self.archive["scope"]["buyer"], "宁德新能源科技有限公司")
        for field in ("old_orders_2021_individual_tonnes", "monthly_2022_Q1",
                      "post_June_per_month", "inventory_legal_title_split"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                orders.validate({**self.archive, "scope": {**self.archive["scope"], field: 0}})

    def test_roll_forward_from_new_agreement(self):
        r = self.y["delivery"]
        self.assertEqual(self.x["prior_quarter_t"], [149.44, 124.15, 399.31])
        self.assertEqual(r["h1_delivered_t"], 243.52)
        self.assertEqual(r["delivered_2021_apr_dec_t"], 672.9)
        b = D(str(self.x["order_t"]))
        exposure = b
        for m, row in enumerate(r["timeline"], 4):
            self.assertEqual(row["month"], f"2022-{m:02d}")
            b -= D(str(row["delivered_t"]))
            exposure += b
            self.assertEqual(b, D(str(row["open_t"])))
        self.assertEqual(b, D("499.40"))
        # Independent bound by summing beginning-of-month balances through July.
        self.assertAlmostEqual(float(exposure / D("673.98")),
                               r["min_weighted_lag_months_if_completed"], places=7)
        self.x["june_open_t"] += 1
        with self.assertRaises(ValueError):
            orders.delivery(self.x)

    def test_april_may_agree_in_cost_and_delivery_tables(self):
        x = self.x
        self.assertEqual(D("34.58") * D("116.10") * 1000, D("4014738"))
        self.assertEqual(x["actual"]["gross_wan"][1], -836.65)
        self.assertEqual(self.y["delivery"]["implied_apr_may_revenue_wan"], 401.4738)
        x["apr_to_jun_t"][1] += 1
        x["apr_to_jun_t"][2] -= 1
        with self.assertRaises(ValueError):
            orders.delivery(x)

    def test_output_definitions_and_overlapping_windows(self):
        r = self.y["production"]
        self.assertEqual(r["q4"]["total_t"], 12561.33)
        self.assertEqual(r["q4"]["lc_qty_t"], 3491.16)
        self.assertEqual(r["q4"]["plants_t"], {"山东鑫动能": 1616.98, "中航信诺": 910.09, "圣钒科技": 0})
        self.assertEqual(r["buyer_minus_supplier_wan"], [225.27, -225.27])
        self.assertEqual(r["partial_finished_goods_gap_t"], -231.45)
        m, y = (r["utilisation"][p] for p in ("M9", "FY"))
        self.assertLess(y["own_pct"], m["own_pct"])
        self.assertGreater(y["all_pct"], m["all_pct"])
        d = r["own_monthly_if_capacity_additive"]
        self.assertAlmostEqual(d["capacity_effect_t"] + d["utilisation_effect_t"],
                               (3 * 10034.26 - 19974.85) / 9, places=4)
        self.x["production"]["M9"]["plants_t"]["圣钒科技"] += 1
        with self.assertRaises(ValueError):
            orders.output_bridge(self.x)

    def test_subcontracting_is_not_a_sale_to_the_processor(self):
        b = self.x["third_party"]
        self.assertEqual(b["processed_t"][0], 3558.31)
        self.assertEqual(b["sold_t"][0], 180.93)
        self.assertEqual(b["their_batches_t"][0], 37.66)
        b["their_batches_t"][0] = b["processed_t"][0]
        with self.assertRaises(ValueError):
            orders.output_bridge(self.x)

    def test_inventory_optimistic_ceiling_and_rounding(self):
        inventory = self.y["inventory"]
        self.assertIsNone(inventory["2021"]["available_t"])
        self.assertEqual(inventory["2020"]["assignment_rounding_t"], .01)
        self.assertEqual(inventory["snapshot"]["shortfall_floor_t"], 214.355)
        self.assertEqual(inventory["snapshot"]["conditional_ceiling_t"],
                         round(2951.46 - (1533.62 + 768.08 + 130.15 + 60), 2))
        self.x["lfp_inventory"]["2021"]["needs_rework_t"] = 0
        with self.assertRaises(ValueError):
            orders.inventory(self.x)

    def test_contract_status_is_not_a_delivery_time(self):
        p = self.x["purchase_book"]
        self.assertEqual([p["versions"][key]["n"] for key in ("WR6", "WR8", "WRY")],
                         [37, 43, 46])
        self.assertEqual(self.y["lc_status"]["elapsed_days"], 51)
        self.assertEqual(self.y["lc_status"]["groups_in_mixed_status"], 2)
        self.assertEqual(self.y["lc_status"]["min_status_errors"], 2)
        self.assertIsNone(p["arrived_t"])
        p["versions"]["WRY"]["ongoing"].remove(53)
        with self.assertRaises(ValueError):
            orders.check_purchases(p)

    def test_unmatched_sales_are_not_new_orders(self):
        bound = self.y["overlap_limits"]
        self.assertAlmostEqual(bound["ad_all_pct_ceiling"], 100 * 3207.685 / 21010.875)
        self.assertLess(bound["ad_short_only_pct_ceiling"], bound["ad_all_pct_ceiling"])
        self.assertEqual(bound["ad_min_outside_t"], 17803.19)
        self.assertIsNone(bound["ad_new_orders_t"])
        self.assertAlmostEqual(bound["wr_year_pct_ceiling"], 100 * 92205.805 / 174650)
        self.x["anda"]["book_t"] -= 1
        with self.assertRaises(ValueError):
            orders.order_limits(self.x)

    def test_pdf_markers_fail_closed_on_redacted_or_duplicate_values(self):
        self.assertEqual(orders.series("成本②492.241,238.121,730.36", "成本②", 3),
                         [492.24, 1238.12, 1730.36])
        for text in ("数额///", "数额1.00，数额2.00"):
            with self.assertRaises(ValueError):
                orders.one(text, "数额")


if __name__ == "__main__":
    unittest.main()
