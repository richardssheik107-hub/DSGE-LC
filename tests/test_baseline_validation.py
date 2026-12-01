"""Independent baseline checks needed for the December 4 model specification."""

from dataclasses import replace
import unittest
import numpy as np

from model.dsge.steady_state import solve_anchor
from model.dsge.state import next_state
from scripts.validate_baseline import (
    capacity_evidence, inventory_evidence,
    investment_evidence, stationary_accounts,
)


class BaselineValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchor = solve_anchor()

    def test_lifetime_capacity_services_match_stationary_capital(self):
        evidence = capacity_evidence(self.anchor)
        self.assertTrue(evidence["passed"])
        self.assertEqual(evidence["case_count"], 36)
        for row in evidence["cases"]:
            if row["R"] == 0:
                self.assertAlmostEqual(row["delta_effective_capacity_over_starts"], 1.0)
            else:
                self.assertLess(row["delta_effective_capacity_over_starts"], 1.0)

    def test_nominal_installed_capital_account_off_stationary_path(self):
        rng = np.random.default_rng(41226)
        for lag in (1, 4):
            for weights in ((), (0.6,), (0.3, 0.6, 0.9)):
                p = replace(self.anchor["parameters"], construction_lag=lag, ramp_weights=weights)
                s = replace(self.anchor["state"], mature=float(rng.uniform(0.1, 2.0)),
                            construction=rng.uniform(0.1, 2.0, lag - 1),
                            ramp=rng.uniform(0.1, 2.0, len(weights)))
                g = replace(self.anchor["choice"], investment=float(rng.uniform(0.1, 2.0)))
                installed = s.mature + np.sum(s.ramp)
                completed = s.construction[0] if lag > 1 else g.investment
                successor = next_state(s, g, np.zeros(4), p)
                expected = (1.0 - p.depreciation) * installed + completed
                self.assertAlmostEqual(successor.mature + np.sum(successor.ramp), expected, places=13)

    def test_discounted_investment_value_retains_future_congestion(self):
        evidence = investment_evidence(self.anchor)
        self.assertTrue(evidence["passed"])
        for row in evidence["cases"]:
            if row["L"] == 1:
                self.assertEqual(row["future_congestion_cost"], 0.0)
            else:
                self.assertGreater(row["future_congestion_cost"], 0.0)
                self.assertLess(row["recursive_continuation_value"], row["discounted_capacity_benefit"])

    def test_owner_income_counterparties_and_procurement_shares(self):
        evidence = stationary_accounts(self.anchor)
        self.assertTrue(evidence["passed"])
        self.assertTrue(evidence["financial_income_has_domestic_counterparties"])
        self.assertEqual(evidence["owners"][3]["operating_or_labor_income"], 0.0)
        self.assertGreater(evidence["owners"][3]["net_interest_income"], 0.0)
        self.assertLess(sum(row["net_interest_income"] for row in evidence["owners"][:3]), 0.0)

    def test_positive_inventory_fails_its_stationary_kkt(self):
        evidence = inventory_evidence(self.anchor)
        self.assertTrue(evidence["passed"])
        self.assertEqual(evidence["rows"][0]["original_complementarity_product"], 0.0)
        for row in evidence["rows"][1:]:
            self.assertGreater(row["original_complementarity_product"], 0.0)


if __name__ == "__main__":
    unittest.main()
