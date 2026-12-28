import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_quote_release as release


def fixture():
    truth = np.tile([0.2, 0.3, 91.0, 0.4], (22, 1))
    wind = truth.copy()
    wind[[0, 1, 13], 0] = -0.2
    wind[[0, 1, 13], 3] = 0.5
    samples = [np.array([[0.2, 0.3, -400.0, 0.4]]) for _ in release.data.DATES]
    samples[1] = np.array([[-0.2, 0.3, -400.0, 0.5]])
    samples[2] = np.array([[0.2, -0.3, -400.0, 0.4], [-0.2, 0.3, 91.0, 0.4]])
    samples[3] = np.array([[0.2, 0.3, -400.0, -0.4], [-0.2, 0.3, 91.0, 0.4]])
    smm = dict.fromkeys(release.data.SMM_DATES, (0.3, 0.29, 0.31))
    smm[release.data.SMM_DATES[0]] = (0.34, 0.298, 0.35)
    return samples, truth, wind, smm


class QuoteReleaseTests(unittest.TestCase):
    def test_portable_report_is_bound_to_public_sources(self):
        report = release.read(release.PUBLIC)
        self.assertEqual(set(report), {"id", "source", "columns", "band", "series"})
        self.assertEqual(report["columns"], ["P", "Q", "PQ", "PQB"])
        self.assertEqual(release.verify(report), release.hash_object(report))
        for series in report["series"].values():
            self.assertEqual(set(series), set(release.LIST))
            for entry in series.values():
                self.assertEqual(set(entry), {"sign", "close"})
                for counts in entry.values():
                    self.assertEqual(set(counts), {"both", "lost", "gained", "neither"})

    def test_paired_comparison_retains_gains_losses_and_same_branch(self):
        series = release.evaluate(*fixture())
        self.assertEqual(series["steel22"]["close"]["both"], [21, 22, 20, 19])
        self.assertEqual(series["steel13"]["close"]["both"], [12, 13, 11, 10])
        self.assertEqual(series["wind22"]["close"]["lost"], [2, 0, 2, 2])
        self.assertEqual(series["wind22"]["close"]["gained"], [1, 0, 1, 1])
        self.assertEqual(series["wind13"]["close"]["lost"], [1, 0, 1, 1])
        self.assertEqual(series["wind13"]["close"]["gained"], [1, 0, 1, 1])

    def test_first_report_center_and_rounding_have_separate_results(self):
        series = release.evaluate(*fixture())
        self.assertEqual(series["smm13"]["sign"], series["steel13"]["sign"])
        self.assertEqual(series["smm13"]["close"]["lost"], [0, 1, 1, 1])
        self.assertEqual(series["range13"], series["steel13"])
        self.assertEqual(series["wind_range13"], series["wind13"])

    def test_interval_endpoint_needs_the_branch_sign_and_error_band(self):
        truth = np.tile([0.2, -0.005, 91.0, 0.4], (13, 1))
        branches = [np.array([[0.2, 0.007, -400.0, 0.4]])] * len(truth)
        lo, hi = np.full(len(truth), -0.008), np.full(len(truth), -0.001)
        hi[0] = 0.003
        scored = release.calc.score(branches, truth, lo, hi)
        self.assertEqual(scored["center"]["close"]["counts"]["PQB"], 0)
        self.assertEqual(scored["interval"]["close"]["counts"]["PQB"], 1)
        with self.assertRaisesRegex(ValueError, "center must lie"):
            release.calc.score(branches, truth, -hi, hi)

    def test_finite_inventory_changes_do_not_enter_comparisons(self):
        samples, truth, wind, smm = fixture()
        before = release.evaluate(samples, truth, wind, smm)
        for block in samples:
            block[:, 2] *= -2.0
        truth[:, 2] = -300.0
        wind[:, 2] = 45.0
        self.assertEqual(release.evaluate(samples, truth, wind, smm), before)

    def test_public_checks_detect_tampered_signature_and_pair_buckets(self):
        series = release.evaluate(*fixture())
        baseline = series["steel22"]["close"]["both"]
        prior = {"series": {"fixture": {"same_sign": {"distance": {
            name: {"hit": count} for name, count in zip(release.calc.COLS, baseline, strict=True)
        }}}}}
        report = dict(id=657, source="fixture-signature", band=0.01,
                      columns=list(release.calc.COLS), series={"fixture": series})
        with (patch.object(release, "read", return_value=prior),
              patch.object(release.trace, "verify") as verify_prior,
              patch.object(release, "signature", return_value="fixture-signature")):
            self.assertEqual(release.verify(report), release.hash_object(report))
            verify_prior.assert_called_once_with(prior)
            with self.assertRaisesRegex(ValueError, "Same source and series"):
                release.verify(dict(report, source="edited"))
            table = series["wind22"]["close"]
            changed = deepcopy(table)
            changed["both"][1] -= 1
            changed["lost"][1] += 1
            series["wind22"]["close"] = changed
            with self.assertRaisesRegex(ValueError, "Price source leaves quantity unchanged"):
                release.verify(report)


if __name__ == "__main__":
    unittest.main()
