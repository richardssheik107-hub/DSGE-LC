"""Protect quantities, stock timing and missing-month semantics in the bridge."""
import unittest

from scripts.prepare_trade_inventory import combine, prepare_inventory, prepare_trade


class TradeInventoryTests(unittest.TestCase):
    def trade_row(self, month, imports="10", exports="3", net="7"):
        return {"date": month + "-01", "碳酸锂进口量（吨）": imports,
                "碳酸锂出口量（吨）": exports, "碳酸锂净进口量（吨）": net}

    def inventory_row(self, day, producer="100", downstream="50", other="25", total="175"):
        return {"date": day, "冶炼厂碳酸锂库存(吨)": producer, "下游碳酸锂库存(吨)": downstream,
                "其他碳酸锂库存(吨)": other, "总计(右轴)": total,
                "日期_2": "1900-01-01", "总计(右轴)_2": "999999"}

    def test_trade_gap_and_reported_net_disagreement_are_preserved(self):
        result, audit = prepare_trade([self.trade_row("2024-01"), self.trade_row("2024-03", net="7.2")])
        self.assertEqual(audit["missing_months_unfilled"], ["2024-02"])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]["smm_lc_net_imports_calculated_t"], 7)
        self.assertEqual(result[1]["smm_lc_net_imports_reported_t"], 7.2)
        self.assertFalse(result[1]["smm_trade_quantity_identity_ok"])
        self.assertAlmostEqual(audit["identity_mismatches"][0]["calculated_minus_reported_t"], -0.2)

    def test_stock_uses_last_actual_date_and_ignores_independent_date_blocks(self):
        rows = [self.inventory_row("2024-02-01"), self.inventory_row("2024-02-28", producer="120", total="194"),
                self.inventory_row("2024-03-07")]
        result, audit = prepare_inventory(rows)
        self.assertEqual(len(result), 1)
        row = result[0]
        self.assertEqual(row["smm_lc_inventory_observation_date"], "2024-02-28")
        self.assertEqual(row["smm_lc_inventory_days_to_month_end"], 1)  # Leap year.
        self.assertEqual(row["smm_lc_inventory_smelters_t"], 120)
        self.assertEqual(row["smm_lc_inventory_component_sum_t"], 195)
        self.assertEqual(row["smm_lc_inventory_reported_total_t"], 194)
        self.assertEqual(row["smm_lc_inventory_sum_discrepancy_t"], 1)
        self.assertEqual(audit["excluded_terminal_month"], "2024-03")

    def test_missing_last_observation_component_is_not_backfilled(self):
        rows = [self.inventory_row("2024-01-04"), self.inventory_row("2024-01-25", producer=""),
                self.inventory_row("2024-02-01")]
        result, _ = prepare_inventory(rows)
        self.assertIsNone(result[0]["smm_lc_inventory_smelters_t"])
        self.assertIsNone(result[0]["smm_lc_inventory_component_sum_t"])

    def test_duplicate_periods_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate trade"):
            prepare_trade([self.trade_row("2024-01"), self.trade_row("2024-01")])
        with self.assertRaisesRegex(ValueError, "Duplicate inventory"):
            prepare_inventory([self.inventory_row("2024-01-04"), self.inventory_row("2024-01-04")])

    def test_cathode_materials_are_not_added_to_lc_inventory(self):
        rows = [{"date": "2024-01-04", "磷酸铁锂周度库存(吨)": "10", "三元材料周度库存(吨)": "20"},
                {"date": "2024-02-01", "磷酸铁锂周度库存(吨)": "11", "三元材料周度库存(吨)": "21"}]
        materials, _ = prepare_inventory(rows, materials=True)
        trade, _ = prepare_trade([self.trade_row("2024-01")])
        result = combine(trade, materials)[0]
        self.assertEqual(result["smm_lfp_material_inventory_t"], 10)
        self.assertEqual(result["smm_materials_inventory_unit"], "tonnes_of_cathode_material_not_lc")
        self.assertNotIn("smm_lc_inventory_reported_total_t", result)
        self.assertFalse(result["smm_materials_inventory_structural_mapping_allowed"])


if __name__ == "__main__":
    unittest.main()
