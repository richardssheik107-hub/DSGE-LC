"""Synthetic controls for original-rank rolling real futures checks."""
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_mark_clock as a
from scripts.lc_evidence.record import read


def leg(code, value, *, active=True, missing=False, in_range=True):
    return {
        "code": code, "close": value, "settle": value + 1,
        "active": active, "missing": missing, "in_range": in_range,
    }


def month(label, first, second):
    return {"month": label, "day": label + "-02", "legs": [first, second, second]}


class QuoteClockTests(unittest.TestCase):
    def test_long_endpoint_can_reject_when_adjacent_endpoints_pass(self):
        branches = np.array([[0., .029, .058], [0., .018, .036]])
        full, adjacent = a.endpoints(branches, np.zeros(3))
        self.assertEqual((full <= a.BAND).tolist(), [False, True])
        self.assertTrue((adjacent <= a.BAND).all())
        np.testing.assert_array_equal(a.interval_pass(branches, a.BAND), full <= a.BAND)

    def test_original_flags_are_mark_specific(self):
        row = month("2025-01", leg("LC2502", 100, in_range=False), leg("LC2503", 102))
        self.assertEqual(a.select_quote(row, 0, "close"), (100., None))
        self.assertEqual(a.select_quote(row, 0, "settle"), (None, "settle_outside_session_range"))
        self.assertEqual(a.select_quote(row, 1, "settle"), (103., None))
        row["legs"][0].update(missing=True, active=False)
        self.assertEqual(a.select_quote(row, 0, "close"), (None, "missing"))

    def test_tenor_and_same_contract_repricing_recombine_after_cpi(self):
        observations = [
            month("2025-01", leg("LC2502", 100), leg("LC2503", 110)),
            month("2025-02", leg("LC2503", 121), leg("LC2504", 121)),
            month("2025-03", leg("LC2504", 100), leg("LC2505", 98)),
        ]
        p = np.log([100.,121.,100.])
        c = np.log([1.,1.03,1.05])
        early, late = a.decompose(observations, p, c, "close")
        self.assertAlmostEqual(early["tenor"], log(1.1))
        self.assertAlmostEqual(early["same_code_reprice"], log(1.1))
        self.assertAlmostEqual(late["tenor"], 0.)
        self.assertAlmostEqual(early["rolling_real"] + late["rolling_real"], -log(1.05))
        observations[0]["legs"][1]["code"] = "LC2504"
        with self.assertRaisesRegex(ValueError, "must be the same code"):
            a.decompose(observations, p, c, "close")

    def test_missing_far_leg_does_not_delete_valid_rolling_fronts(self):
        dates = ("2025-01","2025-02","2025-03")
        inputs = [
            month(dates[0],leg("LC2502",100),leg("LC2503",110,in_range=False)),
            month(dates[1],leg("LC2503",105),leg("LC2504",104)),
            month(dates[2],leg("LC2504",110),leg("LC2505",112)),
        ]
        path = np.log([[101.,106.,111.]])
        score = a.evaluate_one(dates[0],path,dates,dict(zip(dates,inputs,strict=True)),dict.fromkeys(dates,1.),
                               "settle",7)
        self.assertTrue(score["available"])
        self.assertEqual(score["passed"],1)
        self.assertEqual(score["decomposition"][0]["missing_f2"],"settle_outside_session_range")
        self.assertIsNone(score["decomposition"][0]["same_code_reprice"])
        inputs[1]["legs"][0].update(in_range=False)
        fail = a.evaluate_one(dates[0],path,dates,dict(zip(dates,inputs,strict=True)),dict.fromkeys(dates,1.),
                              "settle",7)
        self.assertFalse(fail["available"])
        self.assertEqual(fail["reason"], a.UNAVAILABLE)
        self.assertNotIn("minimum",fail)

    def test_public_certificate_when_present(self):
        if a.PUBLIC.exists():
            self.assertEqual(a.verify(read(a.PUBLIC)), (9,3,6))


if __name__ == "__main__":
    unittest.main()
