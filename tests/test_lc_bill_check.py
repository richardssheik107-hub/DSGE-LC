"""Portable controls and an explicit independent replay of the private billing cases."""
from datetime import date
from pathlib import Path
from statistics import mean
import unittest
from tests.lc_live_highs import setUpModule  # Release the default LP pool at module boundaries.

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import bill_check as bc
from scripts.lc_evidence.record import close, digest, read, require, rows


def loading_lp(rec):
    """Independent LP in *inverse* loading and three unrounded benchmark prices."""
    z = [float(rec[k]) for k in ("lc_transfer_tax_10k_t", "lc_year_end_tax_10k_t", "lc_fix_tax_10k_t")]
    y1, y2 = (float(rec[k]) for k in ("loss_2025_10k", "subsequent_loss_10k"))
    A = [[-1., 1., 0., -y1-.005], [1., -1., 0., y1-.005],
         [0., -1., 1., -y2-.005], [0., 1., -1., y2-.005]]
    sol = linprog([0., 0., 0., -1.], A_ub=A, b_ub=np.zeros(4),
                  bounds=[(p-.005, p+.005) for p in z]+[(0., None)], method="highs")
    require(sol.status in (0, 2), "Unbounded or failed lot check")
    return sol.success and sol.x[-1] > 0


def verify_private(base, out):
    """Rebuild windows, individual lot constraints and quantity witnesses."""
    base, out = Path(base), Path(out)
    r = bc.verify()
    require(read(out/"audit.json") == r, "Private receipt differs")
    for f, sha in r["local_sha256"].items():
        require(digest(out/f) == sha and len(rows(out/f)) == r["row_counts"][f], f)
    c, a, b, daily = bc.inputs(base)
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    old = rows(home/"补采_企业成本/九岭采购与消耗.csv",
               read(bc.doc("firm_cost_extra"))["local_tables"]["九岭采购与消耗.csv"]["sha256"])
    later = bc.measurement(home, "九岭投入与单价.csv")
    gas = {x["period"]: x for x in rows(out/"九岭能源计量.csv") if x["item"] == "gas"}
    prior = [(x["期间"], x["数量"], x["单价元"], x["金额万元"]) for x in old if x["物料"] == "天然气"]
    prior.extend((x["year"], x["qty"], x["unit_price"], x["expense_10k"]) for x in later
                 if x["item"] == "天然气")
    require(set(gas)-{x[0] for x in prior} == {"2019"} and len(prior) == 6, "Existing gas records")
    for y, rate_qty, price, expense in prior:
        close(float(rate_qty), 10000*float(gas[y]["quantity_10k"]), 1e-5)
        close(float(price), float(gas[y]["cny_per_unit"]))
        close(float(expense), float(gas[y]["amount_10k_cny"]))
    for x in rows(out/"九岭原料采购.csv"):
        k = "锂辉石精矿" if x["item"] == "sc" else "纯碱"
        [match] = [t for t in later if t["item"] == k and t["year"] == x["year"]]
        close(float(x["tonnes"]), float(match["qty"]))
        close(float(x["cny_t"]), float(match["unit_price"]))
    lots = rows(out/"未点价逐批核对.csv")
    for x in lots:
        require(loading_lp(x) == (x["same_loading_possible"] == "True"), "Independent loading")
        for field, diff in (("first", "days_min"), ("last", "days_max")):
            days = (date.fromisoformat(x[field])-date.fromisoformat(x["date"])).days
            require(days == int(x[diff]) and days > 0, "Timing")
    # Use integer month comparisons independent of the script's calendar slicing.
    def period(m):
        y, j = map(int, m.split("-"))
        return 12*y+j-1

    basis = {}
    for x in rows(out/"定价时点.csv"):
        j, k = period(x["month"]), x["bill"]
        i = j-period("2022-11")
        refs = [float(d["sc6_usd"]) for d in daily
                if (period(d["month"]) == j-1 if x["month"] >= "2024-01"
                    else period(d["month"])//3 == j//3-1)]
        fx = mean(float(d["cny_per_usd"]) for d in daily if period(d["month"]) == j)
        val = mean(refs)*fx*bc.UNITS["矿石干重"]
        close(float(x["nominal_ore"]), val, 1e-6)
        alt = (float(a[i]["monthly_spot"])-(float(b[i][k])-float(b[i]["ore"]))-val)/float(b[i]["cpi"])
        close(alt, float(x["alternative"]), 1e-6)
        basis[x["month"]] = val
    # The incomplete January bill still affects the weighted-average basis.
    basis["2025-01"] = (mean(float(d["sc6_usd"]) for d in daily if d["month"] == "2024-12")
                        * mean(float(d["cny_per_usd"]) for d in daily if d["month"] == "2025-01")
                        * bc.UNITS["矿石干重"])
    vol = rows(out/"五月原料存量与领用.csv")
    for x in vol:
        def seq(name):
            return list(map(float, x[name].split("|")))

        qty, v = float(x["witness_opening_qty"]), float(x["witness_opening_basis"])
        issued = []
        for j, (pre, use, post, price, balance) in enumerate(zip(
                seq("receipts_before"), seq("usage"), seq("receipts_after"), seq("incoming"),
                seq("ending_quantities"), strict=True)):
            close(price, basis[c[j-9]["month"]]*(1 if x["rule"] == "clock" else .95), 1e-6)
            close(use, float(c[j-9]["output"]), 1e-5)
            require(pre >= 0 and post >= 0 and use > 0 and qty+pre >= use-1e-5, "No borrowing")
            v += pre/(qty+pre)*(price-v)
            issued.append(v)
            close(v, seq("issued_basis")[j], 1e-4)
            qty += pre-use
            if abs(qty) < 1e-5:
                qty = 0.
            if post:
                v += post/(qty+post)*(price-v)
                qty += post
            close(qty, balance, 1e-5)
        close(qty, 0.)
        close(sum(seq("usage")[5:8])*float(x["min_share_3m"]), seq("ending_quantities")[4], 1e-5)
        g = [(float(a[i]["monthly_spot"])-float(b[i][x["bill"]])+float(b[i]["ore"])-issued[i])
             / float(b[i]["cpi"]) for i in (-2, -1)]
        close(*g, 1e-4)
    # Check the realized ordering of every saved LP certificate.
    lp = rows(out/"移动平均边界.csv")
    for x in lp:
        bank, price = (list(map(float, x[n].split("|"))) for n in ("end_values", "issue_values"))
        gaps = []
        for j in range(9):
            i = j-9
            incoming = basis[c[i]["month"]]*(1 if x["rule"] == "clock" else .95)
            s = 1. if incoming >= bank[j] else -1.
            path = s*np.array([bank[j], price[j], bank[j+1], incoming])
            require(np.min(np.diff(path)) > -1e-5, "Wrong moving-average order")
            if "_first_" in x["case"]:
                close(price[j], bank[j+1], 1e-5)
            if j == 0 or (x["case"].endswith("pair") and j < 7):
                continue
            value = (float(a[i]["monthly_spot"])+float(b[i]["ore"])-float(b[i][x["bill"]])-price[j])
            gaps.append((float(c[i]["util_pct"]), value/float(b[i]["cpi"])))
        m = max(0., max(v-w for t, v in gaps for u, w in gaps if t < u))
        close(m, float(x["minimum"]), 1e-5)
    return dict(overlapping_gas=len(prior), lots=len(lots), volume_cases=len(vol), stock_cases=len(lp), tables=len(r["row_counts"]))


class TestBill(unittest.TestCase):
    def test_receipt(self):
        r = bc.verify()
        self.assertEqual(r["files_checked"], 59)
        self.assertEqual(r["daily_dates"], 711)
        self.assertEqual(r["issuer"]["rejected_constant_loading"], 5)
        self.assertEqual(r["issuer"]["in_sample_lots"], 0)
        self.assertEqual(r["missing"]["affected_differences"], 7)
        self.assertEqual(r["supply_side"]["reported"]["all"]["outside"], 6)
        self.assertGreater(r["supply_side"]["reported"]["1"]["minimum_peak_multiple"], 5.)
        self.assertEqual(sum(v["certified_programs"] for v in r["moving_basis"].values()), 736)

    def test_annual_disclosures(self):
        q = bc.verify()["jiuling"]
        self.assertTrue(bc.jiuling.compatible(123., 2., 246.))
        self.assertFalse(bc.jiuling.compatible(123., 2., 247.))
        self.assertEqual(q["gas_2022_2024"], [3.88, 3.88, 3.44])
        self.assertAlmostEqual(q["gas_supplier_gap_2023_10k"], 12864.59+7869.36-20732.61)
        self.assertEqual(q["outside_daily_range"], [True, False])
        self.assertGreater(q["daily_peak_multiple"], 5.)
        h = q["hedging"]
        sold = 45980
        other = 64632.32+60480.92+222861.34+14263.53
        self.assertAlmostEqual(h["price_difference_cny_t"], 1e4*(416387.28-other)/sold)
        self.assertAlmostEqual(h["gross_ex_line_pct"], 100*(other-249059.19)/other)
        self.assertEqual((h["q4_closed_and_sold_t"], h["q4_delivered_t"]), (13729, 2131))

    def test_pricing_clock(self):
        self.assertEqual(bc.reference_months("2023-03"), [])
        self.assertEqual(bc.reference_months("2023-05"), ["2023-01", "2023-02", "2023-03"])
        self.assertEqual(bc.reference_months("2024-01"), ["2023-12"])
        self.assertEqual(bc.reference_months("2025-09"), ["2025-08"])

    def test_shares_and_load(self):
        r = bc.pair_shift([4., 0.], [3., -1.])
        self.assertAlmostEqual(r["required_tv"], .25)
        self.assertIsNone(bc.pair_shift([3., 4.], [1., 2.])["required_tv"])
        self.assertEqual(bc.pair_shift([0., 1.], [2., 3.])["required_tv"], 0.)
        a = bc.bounds([[3., 5.], [2., 4.]], [20., 30.])
        self.assertAlmostEqual(a["common"], 1.)
        self.assertAlmostEqual(a["month_specific"], 0.)
        with self.assertRaises(ValueError):
            bc.bounds([[3., 5.], [2., 4.]], [20., 20.])

    def test_quote_concentration(self):
        self.assertAlmostEqual(bc.concentration([(10., [5., 15.]), (20., [10., 30.])]), 1.)
        with self.assertRaises(ValueError):
            bc.concentration([(100., [8., 9.]), (1., [8., 9.])])

    def test_loading_against_inverse_lp(self):
        for levels, losses, expected in [
            ((12., 13., 15.), (3., 6.), True), ((14., 13., 15.), (-3., 6.), True),
            ((12., 13., 15.), (3., 7.), False), ((14., 13., 15.), (3., -6.), False),
        ]:
            row = dict(zip(("lc_transfer_tax_10k_t", "lc_year_end_tax_10k_t", "lc_fix_tax_10k_t",
                            "loss_2025_10k", "subsequent_loss_10k"), levels+losses, strict=True))
            self.assertEqual(loading_lp(row), expected)
            self.assertEqual(bc.src.constant_loading(row), expected)

    def test_two_issue_orders(self):
        args = ([2., 8.], (7., 7.), [1., 1.], [12., 8.], [4., 5.])
        self.assertAlmostEqual(bc.basis.minimum(*args, False, True)["minimum"], 4.)
        self.assertAlmostEqual(bc.basis.minimum(*args, True, True)["minimum"], 0.)
        self.assertEqual(list(bc.basis.branches([2., 2.], 2., 2.)), [(1, 1)])

    def test_quantity_and_cost_balance(self):
        z = [10., 11., 12., 11., 10., 8., 6., 7., 10.]
        net = [0.]*7+[10., 7.]
        r = bc.basis.carry(z, (8., 8.), [1.]*9, net, [2.]*9)
        self.assertAlmostEqual(r["min_share_3m"], .5)
        self.assertAlmostEqual(r["min_ore_lc_equiv"], 3.)
        with self.assertRaises(ValueError):
            bc.basis.carry(z, (8., 8.), [1.]*9, [0.]*9, [2.]*9)
