"""Portable tests plus independent optional checks against the private archive."""
import unittest
from tests.lc_live_highs import setUpModule  # Release the default LP pool at module boundaries.
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import buildout_firms as f


def seasonal_lp(blocks):
    """Separate quarterly production variables. Impose every YTD bound directly."""
    n = 4 + sum(len(lows) for _, _, lows, _ in blocks)
    rows, rhs = [], []
    offset = 4
    for year, scale, lows, highs in blocks:
        for i, (low, high) in enumerate(zip(lows, highs, strict=True)):
            cap, ytd = np.zeros((2,n))
            cap[i], cap[offset+i] = -scale, 1.
            ytd[offset:offset+i+1] = 1.
            rows.extend([cap,ytd,-ytd])
            rhs.extend([0.,high,-low])
        offset += len(lows)
    answer = linprog(np.r_[np.ones(4), np.zeros(n-4)], A_ub=rows, b_ub=rhs)
    f.require(answer.success, "Independent seasonal LP")
    return answer.fun


class BuildoutFirmTests(unittest.TestCase):
    def test_shares_change(self):
        first = (1, 100, [70,100], [70,100])
        second = (2, 100, [40,90], [40,90])
        for block in (first, second):
            self.assertTrue(f.season([block])["feasible"])
        self.assertAlmostEqual(f.season([first,second])["min_factor"], 1.2)
        self.assertAlmostEqual(seasonal_lp([first, second]), 1.2)

    def test_endpoint_cancellation(self):
        # Lower bounds on two separate flows sum to 80. The shared stock
        # of cumulative production forces at least 90 over the full interval.
        a = (1, 100, [40,90], [50,100])
        self.assertAlmostEqual(f.season([a])["min_factor"], .9)
        self.assertEqual(f.season([a])["certificate"][0]["last"], 2)
        for bad in ([], [(1,0,[1],[2])], [(1,1,[2],[1])], [(1,1,[1,1],[2,1])]):
            with self.assertRaises(ValueError):
                f.season(bad)

    def test_against_quarterly_primal(self):
        rng = np.random.default_rng(3135)
        for _ in range(20):
            blocks = []
            for y,n in ((1,4),(2,3),(3,4)):
                p = np.cumsum(rng.integers(5,30,n))
                blocks.append((y,100,p-1,p+1))
            self.assertAlmostEqual(f.season(blocks)["min_factor"], seasonal_lp(blocks))

    def test_stock_reset_and_common_origin(self):
        def item(year, q, p, end):
            return dict(t=f"{year}Q{q}",year=year,p=p,ph=50,s=p,sh=50,inventory=end)

        # Cross the year boundary; both subsequent dates use their own YTD values.
        series = [item(1,q,3000*q,None) for q in (1,2,3)]
        series += [item(1,4,12000,2000),item(2,1,3000,2600),item(2,2,6000,2700)]
        report, spans = f.stock(series)
        self.assertEqual([v["allowance_t"] for v in spans], [200,200,300])
        self.assertEqual(report["minimum_total_abs_t"], 500.)
        self.assertEqual(report["single_adjustment"], [dict(quarter="2Q1",low_t=500.,high_t=800.)])
        self.assertEqual(report["no_adjustment_required_multiple"], 3.5)


def verify_private(home):
    """Run separately on approved local data. No archive rows are printed."""
    result, tables = f.build(home)
    raw = f.rows(home/"缺口补采_20261217/企业生产补充/02_蓝科原始累计.csv")
    for key,rec in result["nameplate"]["fixed_2024_2025"].items():
        blocks = []
        for yr,cap in [(2024,40000),(2025,41000)]:
            levels = np.array([float(v["累计产量吨"]) for v in raw if v["截至季度"].startswith(str(yr))])
            blocks.append((yr,cap,levels-50*int(key),levels+50*int(key)))
        f.close(seasonal_lp(blocks),rec["min_factor"])

    # Independent sums of published single-quarter flows. At interior quarters
    # the YTD rounding errors cancel. Complete years contribute two half-steps.
    q = f.rows(home/"缺口补采_20261217/企业生产补充/03_蓝科单季差分.csv")
    rows = tables["蓝科库存跨期约束.csv"]
    for (i,j), v in zip(combinations(range(2,15),2),rows,strict=True):
        net = sum(float(r["产量吨"])-float(r["销量吨"]) for r in q[i+1:j+1])
        gap = float(q[j]["期末库存吨"])-float(q[i]["期末库存吨"])-net
        ytd = (i%4 != 3) + int(q[j]["季度"][:4])-int(q[i+1]["季度"][:4])+1
        f.close(gap,v["gap_t"])
        f.close(100+100*ytd,v["allowance_t"])
    print("Verified five seasonal capacity bounds and all 78 inventory spans.")
