import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_v2_calendar_loss as calendar


class CalendarLossTest(unittest.TestCase):
    def test_benchmarks_use_the_correct_information_set(self):
        truth = np.arange(1.0, 23.0)
        result = calendar.compare(np.zeros(22), truth)
        self.assertTrue(result["retrospective"])
        self.assertTrue(result["leave_one_out_mean_descriptive"])
        self.assertEqual(result["previous_scored_month_gap"]["unscored"], "2025-04")
        self.assertEqual(result["previous_scored_month_gap"]["previous_scored"], "2025-03")
        full = result["all_22"]
        later = result["last_14"]
        self.assertEqual((full["n"], later["n"]), (22, 14))
        self.assertEqual(set(full["rules"]), {"model", "flat", "leave_one_out_mean"})
        self.assertAlmostEqual(full["rules"]["leave_one_out_mean"]["mse"],
                               np.mean((22 / 21 * (truth - truth.mean()))**2))
        cases = {
            "first_eight_mean": [4.5] * 14,
            "expanding_mean": [sum(truth[:i]) / i for i in range(8, 22)],
            "previous_scored_month": list(range(8, 22)),
        }
        for rule, predictions in cases.items():
            with self.subTest(rule=rule):
                summary = later["rules"][rule]
                difference = truth[8:] - predictions
                self.assertAlmostEqual(summary["mse"], np.mean(difference**2))
                self.assertAlmostEqual(summary["mae"], np.mean(np.abs(difference)))
                self.assertEqual(summary["direction_hits"], 14)
                self.assertEqual(summary["model_wins"], 0)

    def test_centered_decomposition_and_leave_one_ranges(self):
        truth = np.array([3.0, -2.0, 0.0, 1.0, -4.0] + [0.0] * 17)
        prediction = np.array([2.0, -3.0, -1.0, 0.0, 6.0] + [0.0] * 17)
        result = calendar.compare(prediction, truth)
        full = result["all_22"]["rules"]
        self.assertEqual(full["model"]["direction_hits"], 19)
        self.assertEqual(full["flat"]["model_wins"], 2)
        self.assertEqual(full["flat"]["model_ties"], 18)
        self.assertEqual(full["model"]["worst_error_month"], "2024-12")
        self.assertEqual(full["flat"]["most_influential_model_gain_month"], "2024-12")
        for panel in ("all_22", "last_14"):
            for rule in result[panel]["rules"].values():
                moments = rule["centered"]
                self.assertAlmostEqual(rule["mse"],
                                       moments["centered_mse"] + moments["squared_mean_error"])
                self.assertAlmostEqual(
                    moments["centered_mse"],
                    moments["prediction_variance"] + moments["observed_variance"]
                    - 2 * moments["covariance"],
                )
        model_losses = (prediction - truth)**2
        mse = [np.delete(model_losses, i).mean() for i in range(22)]
        gain = [np.delete(truth**2 - model_losses, i).mean() for i in range(22)]
        np.testing.assert_allclose(full["model"]["leave_one"]["mse"], [min(mse), max(mse)])
        np.testing.assert_allclose(full["flat"]["leave_one"]["model_mse_gain"],
                                   [min(gain), max(gain)])
        json.dumps(result, allow_nan=False)

    def test_rejects_incomplete_or_wrong_shape_inputs(self):
        with self.assertRaises(ValueError):
            calendar.compare(np.ones(21), np.ones(22))
        with self.assertRaises(ValueError):
            calendar.compare(np.ones((22, 2)), np.ones(22))
        invalid = np.ones(22)
        invalid[-1] = np.nan
        with self.assertRaises(ValueError):
            calendar.compare(np.ones(22), invalid)


if __name__ == "__main__":
    unittest.main()
