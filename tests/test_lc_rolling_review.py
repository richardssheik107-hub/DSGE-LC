import unittest

import numpy as np

from scripts.lc_evidence import rolling_review as r


class TestRollingReview(unittest.TestCase):
    def test_truncated_interval_can_bind_more_than_final_maturity(self):
        q, s = np.ones(3), np.array([1., .25, .25])
        _, cuts = r.calendar(q, s, 1., 2)
        value, start, width = r.minimum_peak(q, s, cuts, 0.)
        self.assertEqual((start, width), (0, 1))
        self.assertAlmostEqual(value, .75/1.75)
        self.assertGreater(value, r.minimum_peak(q, s, [k for k in cuts if k[1] == 2], 0.)[0])
        _, f, p = r.construct(q, s, 1., 2, value)
        self.assertAlmostEqual(p, value)
        self.assertAlmostEqual(f, 0.)

    def test_free_carry_changes_infeasibility(self):
        q, s = np.array([1.5, 1., 1.]), np.array([1.3, 1.5, 1.1])
        d, cuts = r.calendar(q, s, 1., 2)
        excess, t = r.turnover_deficit(d, s, 1., 2, cuts, 0., 1.)
        self.assertEqual(t, 0)
        self.assertAlmostEqual(excess, .5)
        w, free, peak = r.construct(q, s, 1., 2, 0.)
        # The last two cohorts can stay committed past the sample. Only month 0 has a full window.
        np.testing.assert_allclose(w["free"], [1.3, .5, 0.])
        self.assertAlmostEqual(free, 1.3/1.5)
        self.assertAlmostEqual(peak, 0.)

    def test_conversion_only_draws_old_free(self):
        q, s = np.array([2., .7, 2.]), np.array([1., 1.2, .3])
        _, rigid, _ = r.construct(q, s, 1., 1, 1.)
        w, flex, _ = r.construct(q, s, 1., 1, 1., True)
        self.assertAlmostEqual(rigid, .5/.7)
        self.assertAlmostEqual(flex, .25)
        self.assertAlmostEqual(w["from_old_free"][1], .5)
        self.assertAlmostEqual(w["free"][0], .5)

    def test_repeated_extension_reduces_to_physical_floor_when_free_is_zero(self):
        q, s = np.ones(5), np.array([.9, .9, .9, .8, .8])
        for a in (1., .99):
            d, cuts = r.calendar(q, s, a, None)
            peak = r.minimum_peak(q, s, cuts, 0.)[0]
            self.assertAlmostEqual(peak, max(1.-q[1:]/d))
            _, free, attained = r.construct(q, s, a, None, peak)
            self.assertAlmostEqual(attained, peak)
            self.assertAlmostEqual(free, 0.)
            self.assertGreater(r.minimum_peak(q, s, r.calendar(q, s, a, 2)[1], 0.)[0], peak)

    def test_original_batches_not_recounted(self):
        q = s = np.ones(3)
        d, _ = r.calendar(q, s, 1., 2)
        dates = ["a", "b", "c"]
        flow = [dict(month=t, release=".5" if i else "", free="0",
                     forward_1="0" if i else ".5", forward_2=".5",
                     forward_3="", forward_4="", forward_5="", forward_6="")
                for i, t in enumerate(dates)]
        witness = r.inspect(q, s, 1., 2, 1., d, flow, 1., dates)
        self.assertEqual(witness, dict(peak=.5, free=0., manufactured=1.))
        flow[2]["release"] = "1"
        with self.assertRaises(ValueError):
            r.inspect(q, s, 1., 2, 1., d, flow, 1., dates)

    def test_public_record(self):
        z = r.validate(r.read(r.OUT))
        self.assertEqual(z["status"], {"optimal": 332, "infeasible": 116})
        grid = {u["horizon"]: u for u in z["data"]["weekly_last"]["carry"] if u["a"] == .99}
        self.assertAlmostEqual(grid[2]["peak"][1]["minimum"], .543255731)
        self.assertAlmostEqual(grid[3]["peak"][1]["minimum"], .318576903)
        self.assertAlmostEqual(grid[2]["min_free"][1], .634196612)
        self.assertAlmostEqual(grid[3]["min_free"][1], .255254851)
        self.assertAlmostEqual(grid[None]["peak"][1]["minimum"], .172992362)
        self.assertLess(grid[4]["peak"][1]["minimum"], .25)
        self.assertAlmostEqual(grid[6]["peak"][1]["minimum"], grid[None]["peak"][1]["minimum"])
        grid[3]["peak"][1]["minimum"] = 0.
        with self.assertRaises(ValueError):
            r.validate(z)


if __name__ == "__main__":
    unittest.main()
