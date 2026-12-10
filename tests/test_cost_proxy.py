"""Checks for the data choices that materially affect cost-shock preparation."""
import math
import unittest

from scripts.prepare_cost_proxy import ar1_diagnostic, cpi_chain, monthly_costs, validate_daily


class CostProxyTests(unittest.TestCase):
    def test_missing_cost_is_not_filled_from_profit_or_another_route(self):
        daily = [
            {"date": "2024-01-02", "route": "spodumene", "cost": 100, "margin": -20},
            {"date": "2024-01-03", "route": "spodumene", "cost": None, "margin": 10},
            {"date": "2024-01-31", "route": "spodumene", "cost": 120, "margin": None},
        ]
        row = monthly_costs(daily, {"2024-01": 2})[0]
        self.assertEqual(row["n_cost_quotes"], 2)
        self.assertEqual(row["n_missing_cost_quotes"], 1)
        self.assertEqual(row["nominal_cost_mean_cny_t"], 110)
        self.assertEqual(row["nominal_cost_last_cny_t"], 120)
        self.assertEqual(row["cpi_deflated_cost_mean_cny202001_t"], 55)
        self.assertFalse(row["structural_m_observation"])

    def test_duplicate_and_nonpositive_costs_fail_without_clipping(self):
        row = {"date": "2024-01-02", "route": "spodumene", "cost": 100}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_daily([row, row])
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_daily([{**row, "cost": 0}])

    def test_cpi_rate_chain_is_rebased_and_yoy_is_not_used(self):
        rows = [
            {"month": "2020-01", "series": "CPI", "measure": "mom", "rate_pct": 5},
            {"month": "2020-02", "series": "CPI", "measure": "mom", "rate_pct": 2},
            {"month": "2020-02", "series": "CPI", "measure": "yoy", "rate_pct": 30},
        ]
        chain = cpi_chain(rows)
        self.assertAlmostEqual(chain["2020-01"], 1)
        self.assertAlmostEqual(chain["2020-02"], 1.02)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cpi_chain(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "gap"):
            cpi_chain([rows[0], {**rows[1], "month": "2020-03"}])

    def test_ar_recovers_known_dynamics_and_does_not_bridge_month_gap(self):
        logs = [1.0]
        for _ in range(11):
            logs.append(0.2 + 0.7 * logs[-1])
        months = [f"2024-{m:02d}" for m in range(1, 13)]
        values = [math.exp(y) for y in logs]
        fit = ar1_diagnostic(months, values)
        self.assertAlmostEqual(fit["rho_proxy"], 0.7, places=9)
        self.assertEqual(fit["n_regression_pairs"], 11)
        # Removing June removes May->June and June->July, not just one pair.
        without_june = ar1_diagnostic(months[:5] + months[6:], values[:5] + values[6:])
        self.assertEqual(without_june["n_regression_pairs"], 9)
        self.assertAlmostEqual(without_june["rho_proxy"], 0.7, places=9)


if __name__ == "__main__":
    unittest.main()
