import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_reprice as reprice


def example():
    parents, model = {}, {}
    curves = {mark: [] for mark in reprice.MARKS}
    for i, target in enumerate(reprice.DATES):
        first = i < 8
        low, high = (.030, .040) if first else (.012, .028)
        n = 64 if target == "2026-03" else 8
        change = np.full((n, 8), low)
        change[n // 2:] = high
        opening = np.full(n, .018)
        parents[target] = dict(u=change, a=opening)
        model[target] = float((opening[:, None] + change).mean())
        for mark, add in zip(reprice.MARKS, (0.0, .001)):
            a, truth = -.004, low + add
            curves[mark].append(dict(
                origin=reprice._prior_month(target), target=target, actual=a + truth, u=truth,
                prediction={"S": .03 if target == "2025-05" else .021, "A": a, "zero": 0.0,
                            "expanding": .019},
                omitted=[],
            ))
    return parents, curves, model


class IndustryRepriceTest(unittest.TestCase):
    def test_original_forecast_rebuild_and_joint_mean_squared_ledger(self):
        parents, curves, model = example()
        detail, summary = reprice.evaluate(reprice.DATES, parents, curves, model)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["parent_layers"],
                         {"0": {"months": 21, "parents": 168, "physical_addresses": 1344},
                          "1": {"months": 1, "parents": 64, "physical_addresses": 512}})
        self.assertLess(summary["model_mean_identity_max"], 1e-14)
        for mark in reprice.MARKS:
            panels = summary["marks"][mark]
            self.assertEqual([x["n"] for x in panels.values()], [22, 14, 13, 9])
            self.assertEqual((panels["all_22"]["deletion_count"], panels["last_14"]["deletion_count"]),
                             (24, 15))
            scored = panels["last_14"]
            point, comp = scored["point"], scored["decomposition"]
            self.assertAlmostEqual(
                point["original_model"]["mse"],
                comp["opening_squared"] + comp["revaluation_squared"] + comp["twice_cross"],
            )
            self.assertAlmostEqual(
                point["no_change"]["mse"] - point["model_change"]["mse"],
                comp["twice_real_times_predicted_revaluation"] - comp["predicted_revaluation_squared"],
            )
            for method in point.values():
                for basis in ("centered", "centered_terminal"):
                    c = method[basis]
                    self.assertAlmostEqual(method["mse"], c["squared_mean_error"] + c["centered_mse"])
                    self.assertAlmostEqual(c["centered_mse"], c["prediction_variance"]
                                           + c["observed_variance"] - 2 * c["covariance"])
            self.assertEqual(sum(point["original_model"]["terminal_direction"].values()), 14)
            self.assertAlmostEqual(scored["model_variance"]["within"], 0.0)
            self.assertAlmostEqual(scored["model_variance"]["between"], .008**2)
            self.assertAlmostEqual(scored["model_variance"]["variance"], .008**2)
        self.assertAlmostEqual(detail["close"]["rows"]["2025-05"]["forecasts"]["previous_natural"],
                               .034)
        json.dumps((detail, summary), allow_nan=False)

    def test_crps_cross_parent_pairs_and_fixed_endpoint_deletion(self):
        parents, curves, model = example()
        detail, summary = reprice.evaluate(reprice.DATES, parents, curves, model)
        for mark, y in (("close", .012), ("settle", .013)):
            x = parents["2025-05"]["u"].ravel()
            oracle = np.abs(x - y).mean() - .5 * np.abs(x[:, None] - x).mean()
            self.assertAlmostEqual(summary["marks"][mark]["last_14"]["crps"]["mixture"]["mean"],
                                   oracle)
            deleted = detail[mark]["deletions"]["last_14"]
            self.assertEqual(deleted["2025-04"]["removed_targets"], ["2025-05"])
            self.assertEqual(deleted["2025-05"]["removed_targets"], ["2025-05", "2025-06"])
            self.assertEqual(deleted["2025-05"]["n"], 12)
            self.assertAlmostEqual(deleted["2025-05"]["differences"]["crps_vs_historical_first_eight"],
                                   oracle - .018)
            self.assertEqual(detail[mark]["deletions"]["all_22"]["2025-03"]["removed_targets"],
                             ["2025-03"])

    def test_support_separates_parent_holes_from_global_interval(self):
        parents, curves, model = example()
        u = parents["2025-05"]["u"]
        u[0, 0] = .022
        model["2025-05"] = float((parents["2025-05"]["a"][:, None] + u).mean())
        for day in ("2025-05", "2025-06", "2025-07"):
            row = next(row for row in curves["close"] if row["target"] == day)
            row["u"] = .020 if day != "2025-07" else .080
            row["actual"] = row["prediction"]["A"] + row["u"]
        detail, summary = reprice.evaluate(reprice.DATES, parents, curves, model)
        by_day = detail["close"]["rows"]
        self.assertEqual(by_day["2025-05"]["support"]["classification"], "between_nodes")
        self.assertTrue(by_day["2025-06"]["support"]["global_contains"])
        self.assertEqual(by_day["2025-06"]["support"]["classification"], "outside_parent_intervals")
        self.assertFalse(by_day["2025-07"]["support"]["global_contains"])
        scored = summary["marks"]["close"]["last_14"]["support"]
        self.assertEqual(scored["counts"], {"discrete": 11, "between_nodes": 1,
                                           "outside_parent_intervals": 2})
        self.assertEqual(scored["global_interval_contains"], 13)

    def test_retains_missing_coverage_without_backfilling_template(self):
        parents, curves, model = example()
        missed = curves["settle"][0]
        missed["prediction"]["A"] = None
        missed["omitted"] = ["A"]
        del curves["settle"][-1]
        detail, summary = reprice.evaluate(reprice.DATES, parents, curves, model)
        self.assertEqual(detail["settle"]["missing"],
                         {"2024-08": ["A"], "2026-06": ["missing_pair"]})
        failed = summary["marks"]["settle"]["last_14"]
        self.assertEqual(failed["coverage"]["historical_template_n"], 7)
        self.assertEqual(failed["coverage"]["omitted"], 1)
        self.assertNotIn("historical_first_eight", failed["crps"])
        self.assertFalse(failed["gates"]["crps_vs_historical_first_eight"]["passed"])
        self.assertFalse(summary["passed"])

    def test_strict_gates_fail_at_equality_and_reject_wrong_date_or_level(self):
        parents, curves, model = example()
        for day, book in parents.items():
            book["u"][:] = 0.0
            model[day] = float(book["a"].mean())
        _, summary = reprice.evaluate(reprice.DATES, parents, curves, model)
        self.assertFalse(summary["point_passed"])
        self.assertFalse(summary["distribution_passed"])
        model["2025-05"] = .015
        with self.assertRaisesRegex(ValueError, "monthly terminal model identity"):
            reprice.evaluate(reprice.DATES, parents, curves, model)
        model["2025-05"] = .018
        row = next(row for row in curves["close"] if row["target"] == "2025-05")
        row["origin"] = "2025-03"
        with self.assertRaisesRegex(ValueError, "calendar gap"):
            reprice.evaluate(reprice.DATES, parents, curves, model)


if __name__ == "__main__":
    unittest.main()
