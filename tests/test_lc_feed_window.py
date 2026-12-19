"""Portable hand-computable checks, and an opt-in private full-path audit."""

import unittest

import numpy as np

from scripts.lc_evidence import feed_window as fw
from scripts.lc_evidence import feed_window_solve as su
from scripts.lc_evidence import feed_window_sources as sources
from scripts.lc_evidence.record import read


def sample(q, demand, net=None, survey=None, survival=1.):
    n = len(q)
    return su.Ledger(np.array(q, float), np.array(demand, float),
                     np.ones(n) if net is None else np.array(net, float),
                     np.zeros(n+1), np.zeros((n+1, 0)) if survey is None else np.array(survey, float),
                     survival)


class CalendarFlows(unittest.TestCase):
    def test_preopening_inputs_do_not_supply_unrelated_months(self):
        # First load already in process. Month three must come from months two and three.
        m = sample([8, 1, 1], [2, 1, 4])
        answer = su.solve(m, m.load, np.zeros(3), diagnose=True)
        self.assertAlmostEqual(answer["value"], 1.)
        self.assertEqual(answer["first_bad"], 2)
        self.assertEqual(answer["first_interval"], (1, 2))
        self.assertAlmostEqual(su.solve(m, m.load, m.load, "second")["value"], .5)
        self.assertAlmostEqual(su.solve(m, m.load, m.load, "opening")["value"], 0.)

    def test_opening_and_second_month_are_different_minima(self):
        m = sample([1, 1], [4, 2])
        beginning = su.solve(m, m.load, m.load, "opening")
        self.assertAlmostEqual(beginning["value"], 4/6)
        self.assertAlmostEqual(beginning["schedule"][0].sum(), 4.)
        self.assertAlmostEqual(su.solve(m, m.load, m.load, "second")["value"], 0.)

    def test_short_intervals_and_partial_eligibility(self):
        # A long-eligible batch in the second month cannot fix month one's shortage.
        m = sample([1, 7], [5, 6])
        res = su.solve(m, np.array([1., 6.]), np.array([0., 6.]), diagnose=True)
        self.assertAlmostEqual(res["value"], 3.)
        self.assertEqual(res["first_interval"], (0, 0))

    def test_free_flow_is_not_a_share_of_imports(self):
        m = sample([1, 4], [3, 1], [1, 7])
        a = su.free_addition(m, np.zeros(2))
        b = su.solve(m, np.zeros(2), np.zeros(2))
        self.assertAlmostEqual(a["value"], 2.)
        self.assertAlmostEqual(b["value"] * sum(m.net), 16.)
        self.assertGreater(b["value"], 1.)

    def test_holding_the_same_fraction_can_create_a_conflict(self):
        # Month one requires share <= 0.25, the third >= 0.75. A middle
        # surplus makes every isolated interval separately possible.
        m = sample([3.5, 5., 1.5], [3., 3., 3.], survey=[[2], [4], [4], [2]])
        res = su.solve(m, np.zeros(3), np.zeros(3), diagnose=True)
        self.assertEqual(res["first_bad"], 2)
        self.assertNotIn("first_interval", res)
        self.assertAlmostEqual(res["value"], .5)
        v = sample(m.output, m.load, survey=np.diag([2., 4., 4., 2.]))
        self.assertAlmostEqual(su.free_addition(v, np.zeros(3))["value"], 0.)
        self.assertAlmostEqual(su.min_spread(v, np.zeros(3))["value"], 1/6)

    def test_days_are_not_a_two_month_lag(self):
        # The third month needs half of its 4 t already fed in month one.
        m = sample([8, 1, 1], [2, 1, 4])
        days = np.array([31, 28, 31])
        prior = np.array([31, 31, 28])
        self.assertEqual(fw.elapsed(m, days, prior, False), 29)
        self.assertEqual(fw.elapsed(m, days, prior, True), 44)

    def test_limits_respect_real_month_lengths(self):
        pieces = np.ones((2, 4))
        profiles = {k: a for k, a, _ in fw.limits(pieces, np.array([28., 31.]))}
        np.testing.assert_allclose(profiles["typical"], [44/28, 44/31])
        np.testing.assert_allclose(profiles["wide"], [1 + 50/28, 1 + 50/31])

    def test_storage_loss_reduces_available_stock(self):
        m = sample([1, 1], [2, 1], survey=[[1.], [0.], [0.]], survival=.9)
        res = su.solve(m, np.zeros(2), np.zeros(2))
        self.assertAlmostEqual(res["value"], .1)

    def test_reject_negative_nonfinite_and_inconsistent(self):
        with self.assertRaises(ValueError):
            sample([1, -1], [1, 1])
        with self.assertRaises(ValueError):
            sample([1, 1], [1, np.nan])
        with self.assertRaises(ValueError):
            sample([1, 1], [1, 1], [0, 1])
        with self.assertRaises(ValueError):
            su.solve(sample([1, 1], [1, 2]), np.zeros(2), np.ones(2))

    def test_interval_duality_against_monthly_program(self):
        rng = np.random.default_rng(20261219)
        for _ in range(16):
            d = rng.uniform(.1, 2., 6)
            m = sample(rng.uniform(.1, 2., 6), d, rng.uniform(.1, 1., 6),
                       rng.uniform(.1, 1., (7, 3)), .99)
            one = rng.uniform(size=6) * d
            two = rng.uniform(size=6) * one
            a = su.solve(m, one, two, diagnose=True)
            b = su.solve(m, one, np.zeros(6))
            c = su.free_addition(m, one)
            self.assertLess(a["error"], 1e-8)
            self.assertLessEqual(a["value"], b["value"] + 1e-8)
            self.assertLessEqual(c["value"], b["value"] * m.net.sum() + 1e-8)


class WarehouseAndAudit(unittest.TestCase):
    def test_day_matching_and_factory_exclusion(self):
        d1, d2 = "2025-01-02", "2025-01-03"
        stock = {d: dict(other_t="10", stock_t="100") for d in (d1, d2)}
        daily = {d: dict(total="16", fx168="True", mirror=str(d == d1)) for d in (d1, d2)}
        lines = [dict(date=d1, warehouse=k, today=n, reg=n, last=0, logout=0)
                 for k, n in [("建发上海", 9), ("厦门建益达（建发上海）", 7)]]
        out, records = sources.warehouse_table(stock, daily, lines)
        self.assertEqual(out["details"], 1)
        self.assertEqual(out["incompatible"], [])
        self.assertEqual(records[0]["selected_t"], 9)
        self.assertIsNone(records[1]["selected_t"])
        with self.assertRaises(ValueError):
            sources.warehouse_table(stock, daily, lines[:1])
        with self.assertRaises(ValueError):
            sources.warehouse_table(stock, daily, lines * 2)

    def test_saved_scope(self):
        saved = read(fw.REPORT)
        fw.verify(saved)
        self.assertEqual(saved["calculations"]["previous_checks"], 64)
        self.assertEqual(saved["warehouse"]["details"], 54)
        self.assertEqual(saved["warehouse"]["conflicts_with_second_total"], 3)
        self.assertEqual(saved["calculations"]["reference"]["low"]["earliest_days"], 32)
        for s in sources.CATALOG["sources"].values():
            self.assertTrue(s["url"].startswith("https://") and len(s["sha256"]) == 64)
            self.assertTrue(s["locate"] and s["unit"])


if __name__ == "__main__":
    unittest.main()
