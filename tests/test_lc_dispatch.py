"""Portable checks for frozen aggregate evidence and analytic identities. No private input."""

from itertools import product
from math import log
import unittest

from scripts.lc_evidence import dispatch as d, dispatch_bridge as bridge, dispatch_calendar as cal
from scripts.lc_evidence.dispatch_run import RECEIPT, FILES
from scripts.lc_evidence.record import check_hashes, read


class DispatchMethod(unittest.TestCase):
    def test_gaps_calendar_and_endpoints(self):
        t = [dict(Q=.1, U=.2, sichuan5=None if i in (0, 3) else i) for i in range(7)]
        self.assertFalse(d.eligible(t, 0, [1]))
        self.assertFalse(d.eligible(t, 6, [-1]))
        self.assertFalse(d.eligible(t, 5, range(4)))
        self.assertTrue(d.eligible(t, 5, [1]))
        self.assertEqual(d.overlap_drop(range(4, 10), [1], 5), [4, 8, 9])
        self.assertEqual(d.overlap_drop(range(4, 10), range(4), 5), [4])
        self.assertEqual(d.runs([2, 3, 6, 8, 9]), [[2, 3], [6], [8, 9]])

    def test_ranks_and_no_winner(self):
        self.assertEqual(d.ranks([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
        for vals, expected in [([.1, 0, .4], None), ([-.2, -.2, .4], None), ([.1, -.3, -.4], 2)]:
            self.assertEqual(d.strict_winner([dict(lag=i, r=r) for i, r in enumerate(vals)]), expected)
        self.assertRaises(ValueError, d.corr, [1, 1, 1], [1, 2, 3])

    def test_rounding_uses_one_level_per_endpoint(self):
        x = [1., -3., 2.]
        u = [40, 51, 50, 60]
        b = d.slope_bounds([1, 2, 3], x, u, .5)
        all_values = []
        for e in product([-.5, .5], repeat=len(u)):
            y = [log(a+z) for a, z in zip(u, e)]
            all_values.append(d.corr(x, [v-w for v, w in zip(y[1:], y)])[1])
        self.assertAlmostEqual(b[0], min(all_values))
        self.assertAlmostEqual(b[1], max(all_values))
        self.assertRaises(ValueError, d.slope_bounds, [1, 2, 2], x, u, .5)

    def test_monotone_bound_is_conditional(self):
        self.assertIsNone(bridge.direction_bound(20, 20, 2, 3, .5))
        self.assertIsNone(bridge.direction_bound(20, 20.5, 2, 1, .5))
        self.assertEqual(bridge.direction_bound(20, 21, 3, 1, .5), 2)
        self.assertEqual(bridge.direction_bound(20, 21, 1, 3, .5), 0)

    def test_between_group_covariance(self):
        r = cal.split_cov([0, 0, 2, 2], [1, 1, -1, -1], [True, True, False, False])
        self.assertEqual(r, dict(total=-1., within17=0., within_other=0., between=-1.))
        self.assertRaises(ValueError, cal.split_cov, [1, 2], [1, 3], [True, True])


class DispatchReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = read(RECEIPT)
        cls.r = cls.a["primary"]

    def test_input_hashes_and_scope(self):
        check_hashes(self.a, FILES)
        self.assertEqual(self.a["parent"], d.S["parent"])
        self.assertEqual(set(self.a["row_counts"]), set(self.a["local_sha256"]))
        self.assertEqual(sum(self.a["row_counts"].values()), 2453)
        self.assertEqual(len(self.a["row_counts"]), 22)
        for key in ("causal_identification", "forecast", "real_data_estimation"):
            self.assertIs(self.r[key], False)
        self.assertIsNone(self.r["candidate"])
        self.assertEqual(self.r["report_pairs"], 32)
        self.assertEqual(self.r["common_report"], 17)
        self.assertEqual(self.r["common_selected"], 16)

    def test_support_rank_and_reporting(self):
        r = self.r
        self.assertEqual(len(r["windows"]), 24)
        self.assertEqual(r["vote_count"], 70)
        for y in d.OUT:
            for group, counts in (("common", [17]*4), ("available", [26,25,25,24]), ("through", [26,23,20,17])):
                rows = [v for v in r["windows"] if v["window"]==group and v["outcome"]==y]
                self.assertEqual([v["n"] for v in rows], counts)
                self.assertTrue(all(v["same"]+v["opposite"]+v["zero"]==v["n"] for v in rows))
        self.assertTrue(all(v["low"] <= v["slope"] <= v["high"] for v in r["rounding"]))
        self.assertEqual([sum(v["minimum_r_counts"].values()) for v in r["leave_one"]], [17, 17])
        # Within-run centering equals calendar-year centering only on this frozen sample.
        runs = d.runs([d.GRID.index(m) for m in r["eligible_months"]])
        self.assertTrue(all(len({d.GRID[i][:4] for i in g}) == 1 for g in runs))
        self.assertEqual(len(runs), len({m[:4] for m in r["eligible_months"]}))

    def test_scope_of_sensitivity(self):
        ex = self.a["exploration"]
        self.assertTrue(ex["exploratory"])
        self.assertEqual(ex["selected_report_switch_months"], ["2023-10"])
        self.assertEqual(ex["lagged_gap_q_opposite_months"], ["2024-07", "2025-06"])
        self.assertEqual([v["all_opposite"] for v in ex["static_check"]], [10, 6])
        self.assertEqual([v["n"] for v in ex["static_check"]], [26, 17])
        q, = [v["min"] for v in ex["last_month_deletions"] if v["outcome"]=="Q"]
        self.assertEqual(q["dropped"], "2023-09|2023-10|2023-11")
        self.assertEqual(q["same"], q["up"])
        self.assertAlmostEqual(q["r"], -.00057843885, places=9)
        self.assertEqual(self.a["proxy"]["opposite_gap"], 67)
        self.assertEqual(self.a["proxy"]["matched"], 136)
        self.assertFalse(self.a["firms"]["procurement"]["quarterly_to_monthly_allocations"])

    def test_same_cost_coverage_partition(self):
        r = self.a["calendar_check"]
        self.assertTrue(r["exploratory"])
        table = {s["group"]: s for s in r["contrasts"] if s["signal"]=="spot_less_book"
                 and s["outcome"]=="Q" and s["lag"]==1}
        for field in ("n", "same", "opposite", "zero"):
            full = table["balanced"][field]
            self.assertEqual(full, table["primary17"][field]+table["outside17"][field])
            self.assertEqual(full, table["jan_may"][field]+table["jun_dec"][field])
        self.assertEqual([table[g]["same"] for g in ("primary17", "outside17", "balanced")], [14, 6, 20])
        for v in r["covariance"]:
            self.assertAlmostEqual(v["total"], v["within17"]+v["within_other"]+v["between"])


def verify_daily(home, out):
    """Optional private replay from daily data, including the expansion's monthly price inputs."""
    import pandas as pd
    import numpy as np
    from scripts.lc_evidence.record import digest, doc, read, require
    from scripts.lc_evidence.dispatch import SUPP
    from scripts.lc_evidence.dispatch_run import RECEIPT

    def table(path, expected):
        require(digest(path) == expected, "Unexpected " + path.name)
        return pd.read_csv(path, float_precision="round_trip")

    receipt = read(RECEIPT)
    local = receipt["local_sha256"]
    source = read(SUPP)["local_sha256"]
    daily = read(doc("measurement"))["local_output_sha256"]["计算结果"]
    v = table(home/"缺口补采_20261217/核验表/三工艺成本原列.csv", source["三工艺成本原列.csv"])
    w = table(home/"计算结果/daily_local.csv", daily["daily_local.csv"])
    w = w.dropna(subset=["sc_cost", "P", "sc6_usd", "sc6_cny", "cny_per_usd"])
    dates = table(out/"成本代理逐日.csv", local["成本代理逐日.csv"]).set_index("day")
    cover = table(out/"成本代理覆盖.csv", local["成本代理覆盖.csv"]).set_index("month")
    diff = table(out/"成本代理跨月.csv", local["成本代理跨月.csv"]).set_index("month")
    costs = ["sc_cost", "low_mica_cost", "high_mica_cost"]
    ok = v.groupby("day")[costs].nunique().eq(1).all(axis=1)
    observed = v.groupby("day").sc_cost.first().rename("th").to_frame()
    observed = observed.join(w.set_index("date")[["sc_cost","P"]], validate="one_to_one")
    ok_market = ok & observed.P.notna()
    require(ok.index.equals(dates.index) and ok.equals(dates.stable) and ok_market.equals(dates.matched),
            "Day set or conflict resolution changed")
    match = observed.loc[ok_market].copy()
    match["opposite"] = ((match.P-match.th)*(match.P-match.sc_cost) < 0)
    require(match.opposite.tolist() == dates.loc[ok_market,"opposite"].tolist(), "Opposite sign days")
    monthly = match.groupby(match.index.str[:7]).agg(dict(th="mean", sc_cost="mean", opposite="sum"))
    np.testing.assert_allclose(monthly, cover.loc[monthly.index,["th","book","opposite_days"]])
    full = w.groupby("month")[["P","sc_cost"]].mean().loc[cover.index]
    np.testing.assert_allclose(full, cover[["full_spot","full_book"]])
    change = np.log(monthly[["th","sc_cost"]].reindex(cover.index).div(cover.cpi,axis=0)).diff()*100
    valid = change.dropna()
    require(valid.index.equals(diff.index), "Missing calendar pair")
    np.testing.assert_allclose(valid, diff[["th","book"]], atol=1e-10)
    # Always-up reference for each disjoint group, computed from the original production levels.
    from scripts.lc_evidence.dispatch import PHASE1
    first = table(home/"第一阶段交付_20261217/联合观察.csv", read(PHASE1)["local_sha256"]["联合观察.csv"])
    rising = first.set_index("month").sc_t.diff().gt(0)
    report = receipt["calendar_check"]
    start, end = report["full_range"]
    subset = rising.loc[start:end]
    inside = subset.index.isin(receipt["primary"]["eligible_months"])
    require([subset[inside].sum(), subset[~inside].sum(), subset.sum()] == [13, 8, 21], "Up reference")
    print(len(match), int(match.opposite.sum()), len(valid), len(full), len(subset))
