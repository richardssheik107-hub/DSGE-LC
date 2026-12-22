"""Covariance changes on a common calendar, phase clocks and public ledger identities."""
from copy import deepcopy
import statistics as stats
import unittest

import numpy as np

from scripts.lc_evidence import within_quote as study, within_quote_clock as clock
from scripts.lc_evidence.record import read

m, inputs = study.m, study.wi


class Accounting(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7691)
        self.group = m.coordinates(rng.normal(size=(21, 10)), rng.normal(size=(20, 10)))
        self.tick = {k: rng.normal(size=(20, 10)) for k in ["preclose", "open", "pre", "post"]}

    def test_direct_sample_covariances(self):
        p, old, f = self.group
        for a, b in m.SPANS+m.STEPS:
            ans = m.decomposition(self.group, a, b)
            g = p[:, a]-old[:, a]
            h = p[:, b]-old[:, b]
            x = f[:, a]-p[:, a]
            y = f[:, b]-p[:, b]
            scale = stats.stdev(h)*stats.stdev(y)
            self.assertAlmostEqual(scale, ans["normalization"])
            self.assertAlmostEqual(stats.correlation(g, x), ans["initial"])
            self.assertAlmostEqual(stats.correlation(h, y), ans["ending"])
            for u, v, k in [(g, y-x, "reprice"), (h-g, x, "window"), (h-g, y-x, "interaction")]:
                self.assertAlmostEqual(stats.covariance(u, v)/scale, ans[k])
            self.assertAlmostEqual(stats.covariance(g, x)/scale-ans["initial"], ans["rescale"])
            self.assertAlmostEqual(-stats.covariance(old[:, b]-old[:, a], x)/scale,
                                   ans["components"]["window"]["previous"])
            self.assertAlmostEqual(stats.covariance(g, f[:, b]-f[:, a])/scale,
                                   ans["components"]["reprice"]["f"])
            self.assertAlmostEqual(stats.covariance(old[:, b]-old[:, a], p[:, b]-p[:, a])/scale,
                                   ans["components"]["interaction"]["previous_spot"])
            study.validate_entry(ans)

    def test_no_move_and_previous_window(self):
        p, old, f = [np.round(u*10) for u in self.group]
        p[:, 6] = p[:, 2]
        f[:, 6] = f[:, 2]
        ans = m.decomposition((p, old, f), 2, 6)
        self.assertIsNone(ans["move_corr"])
        self.assertEqual(ans["window"], ans["components"]["window"]["previous"])
        self.assertEqual(ans["reprice"], ans["interaction"])
        self.assertEqual(ans["interaction"], 0.)
        study.validate_entry(ans)
        with self.assertRaises(ValueError):
            m.coefficient(np.ones(8), np.arange(8))

    def test_phase_allocation(self):
        p, old, f = self.group
        r = m.phase(self.group, self.tick, 2, 5)
        g = p[:, 2]-old[:, 2]
        scale = stats.stdev(p[:, 5]-old[:, 5])*stats.stdev(f[:, 5]-p[:, 5])
        for i in range(3, 6):
            phase = [f[:, i-1], *[self.tick[u][:, i] for u in ["open", "pre", "post", "preclose"]],
                     f[:, i]]
            expected = [stats.covariance(g, phase[k+1]-phase[k])/scale for k in range(5)]
            np.testing.assert_allclose(r["steps"][i-3], expected, atol=1.e-13)
        c = m.factor(self.group, f+3., 2, 5)
        self.assertAlmostEqual(c["difference"], 0.)
        self.assertAlmostEqual(c["other"], sum(r["total"]))

    def test_group_terms(self):
        first = np.arange(20) < 6
        a = m.leadership(self.group, first, 0, 9)
        b = m.leadership(self.group, ~first, 0, 9)
        for k in m.VALUES:
            np.testing.assert_allclose(a[k], [b[k][1], b[k][0], b[k][2]], atol=1.e-12)
        p, old, f = self.group
        g, x = p[:, 0]-old[:, 0], f[:, 0]-p[:, 0]
        within = stats.covariance(g[first], x[first])*5
        total = stats.stdev(g)*stats.stdev(x)*19
        self.assertAlmostEqual(within/total, a["initial"][0])
        with self.assertRaises(ValueError):
            m.leadership(self.group, np.ones(20, bool), 0, 9)

    def test_monthly_gaps_and_missing_contract_days(self):
        for n in (15, 17, 20):
            for w in (1, 3):
                masks = m.masks(n, w)
                self.assertEqual(len(masks), n+2-w)
                for start, mask in enumerate(masks):
                    bad = set(range(start, start+w))
                    wanted = [not ({k, k+1} & bad) for k in range(n)]
                    np.testing.assert_array_equal(mask, wanted)
        cols = tuple(q.copy() for q in self.group)
        cols[-1][12, 7] = np.nan
        self.assertEqual(m.summary(cols)["n"], 19)
        self.assertAlmostEqual(m.summary(cols)["spans"]["3-6"]["ending"],
                               m.decomposition(m.take(cols, np.arange(20) != 12), 2, 5)["ending"])
        cols[-1][:18, 7] = np.nan
        self.assertFalse(m.summary(cols)["available"])

    def test_later_spot_not_used_in_current_term(self):
        p, old, f = (u.copy() for u in self.group)
        before = m.extension((p, old, f), self.tick["pre"])
        p[:, 6:] += np.arange(20)[:, None]
        after = m.extension((p, old, f), self.tick["pre"])
        self.assertEqual(before["reprice"], after["reprice"])
        self.assertNotAlmostEqual(before["df_next"], after["df_next"])
        self.assertAlmostEqual(before["df_later"], after["df_later"])
        self.assertAlmostEqual(after["spot_10"]+after["remaining_10"], before["reprice"])


class Observations(unittest.TestCase):
    def test_previous_lead_only(self):
        rows = [dict(trade_date=d, volume=v, open_interest=h, contract=c)
                for d, c, v, h in [("past", "A", 8, 7), ("past", "B", 2, 2),
                                   ("today", "B", 90, 90), ("past", "C", 0, 70)]]
        self.assertEqual(inputs.leading(rows, "past"), "A")
        rows[0]["volume"] = 2
        with self.assertRaises(ValueError):
            inputs.leading(rows, "past")
        rows[0]["volume"] = 1
        with self.assertRaises(ValueError):
            inputs.leading(rows, "past")

    def test_positive_volume_boundaries(self):
        row = dict(previous="", seen=0, traded=0, volume=0., turnover=0., before="", after="",
                   late_volume=0., at_min=float("inf"), at_max=0., different=0)
        def stamp(t, x, n):
            inputs.tape.classify([b"a", ("2025-01-01 "+t).encode(), str(x), str(n), str(n*x)], row)
        for j, t in enumerate(["09:58:34", "09:59:58", "10:00:00", "10:10:59", "10:11:00",
                               "10:11:03", "15:00:00", "15:00:01"]):
            stamp(t, j+10, int(j not in [1, 4]))
        self.assertEqual((row["before_price"], row["after_price"]), (10., 15.))
        self.assertEqual((row["early_final"], row["final"], row["late_volume"]), (16., 17., 1.))
        self.assertEqual(row["traded"], 6)
        with self.assertRaises(ValueError):
            stamp("10:01:00", 10, 1)

    def test_conditioned_clock(self):
        result = clock.validate(read(clock.OUT))
        self.assertEqual(result["dates"], ["2024-09", "2025-07"])
        control = result["quotes"]["close"]["contrast"]["3-6"]
        self.assertEqual(control["difference"], 0.)
        result["quotes"]["after_price"]["contrast"]["1-10"]["difference"] += .1
        with self.assertRaises(ValueError):
            clock.validate(result)

    def test_portable_reference(self):
        r = study.validate(read(study.OUT))
        self.assertEqual(r["activity"]["snapshots"], 2949369)
        self.assertEqual(r["activity"]["timing"]["affected"], 0)
        self.assertEqual(r["activity"]["one_price"]["different"], 5)
        for panel in r["panels"].values():
            self.assertEqual(panel["prior_leaders"], 6)
            self.assertEqual(len(panel["stamps"]["common"]), 21)
            self.assertEqual(panel["alternative"]["settlement_in_range"]["test"]["n"],
                             panel["primary"]["n"]-1)
        bad = deepcopy(r)
        bad["panels"]["full"]["leadership"]["1-10"]["window"][1] += .02
        with self.assertRaises(ValueError):
            study.validate(bad)
        r["sources"]["index"] = ""
        with self.assertRaises(ValueError):
            study.validate(r)


if __name__ == "__main__":
    unittest.main()
