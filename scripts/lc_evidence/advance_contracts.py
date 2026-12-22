"""Separate reservation, lot pricing, physical delivery and settlement using three public filings.

The local archive retains the original files and derived monthly rows. Only the
source catalogue, aggregate checks and model diagnostics are publishable here.
"""
import argparse
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY / "lc_evidence_advance_contracts_20261223.json"
CAT = ROOT / "references/lc_evidence_toll_overlap_20261220.json"
FILES = [CAT, Path(__file__).resolve()]
SOURCE = {
    "kh": dict(file="kh.pdf", date="2023-02-14", pages=[2, 3, 5, 6],
               url="https://static.cninfo.com.cn/finalpage/2023-02-14/1215864987.PDF",
               retrieved="2026-12-22T23:01:08.659411+00:00", size=1357875,
               sha256="867cac6b822ca0784f9cafa07d8b55445c545f40c5b57d2928fe809448cb8cba"),
    "rj": dict(file="rj.pdf", date="2017-12-26", pages=[1, 2],
               url="https://static.cninfo.com.cn/finalpage/2017-12-26/1204254223.PDF",
               retrieved="2026-12-22T23:01:08.595315+00:00", size=151787,
               sha256="7cd17c5e384151f7f5e0056426ea278526ae12204790d17179799d4652cc8983"),
    "trade1": dict(read(CAT)["sources"]["trade1"], pages=[768],
                   scope="Capacity reservation and delayed construction, note 6"),
}
PLAN = dict(year=2022, common_months=list(range(4, 13)), lags=list(range(4)),
            units=["t", "CNY 10k", "CNY/kg", "CNY/kg"], rounding=0.005,
            prices="Cathode maker's Li2CO3 purchasing cost and same filing's monthly SMM series.",
            interpretation="Timing screen only. No receipt-day, title, or pre-built tonnes imputed.",
            source=SOURCE)


def pages(path, tag):
    from pypdf import PdfReader
    v = SOURCE[tag]
    require(path.stat().st_size == v["size"] and digest(path) == v["sha256"], tag)
    pdf = PdfReader(path)
    return {n: re.sub(r"\s+", "", pdf.pages[n - 1].extract_text()) for n in v["pages"]}


def terms(rj, trade):
    require("库存锂精矿" in rj[1] and "经委托加工成碳酸锂后进行销售" in rj[1]
            and "2017年12月24日至2018年3月31日" in rj[1], "Source and term")
    s = rj[2]
    amount = re.search(r"电池级碳酸锂：(\d+)吨，([\d.]+)万元/吨，总价(\d+)万元", s)
    q, p, total = map(float, amount.groups())
    pre = float(re.search(r"签订后3日内乙方应向甲方预付碳酸锂货款(\d+)万元", s)[1])
    due = list(map(int, re.findall(r"(\d+)%", s[s.index("乙方收到甲方货物后"):s.index("3、合同期限")])))
    require(due == [35, 45, 20] and sum(due) == 100 and "预付款后3日内乙方开始" in s
            and all(t in s for t in ["3个工作日", "10个工作日", "60天内", "预付款可抵扣",
                                      "逾期发货金额的千分之一", "逾期超过15天"]), "Net bill")
    close(q * p, total)
    note = trade[768].split("注6：")[-1]
    require(all(t in note for t in ["2022年11月14日", "江西宏信", "2023年4月30日", "无法按计划交付",
                                    "更新的交付计划来抵扣"]), "Construction and rescheduling")
    pay, pilot, plant = re.search(r"预付([\d,]+)万元产能预定金.*?中试线(\d+)%产能.*?量产线(\d+)%产能",
                                  note).groups()
    return dict(rj=dict(tonnes=q, price_10k_per_t=p, value_10k=total, prepayment_10k=pre,
                        advance_fraction=pre / total, balance_if_fully_offset_10k=total - pre,
                        gross_lot_percent=due, realised_delivery=None, prepared_tonnes=None),
                trade1=dict(reservation_10k=int(pay.replace(",", "")), pilot_percent=int(pilot),
                            commercial_percent=int(plant), on_schedule=False, prepared_tonnes=None))


def quality(q, x, u, annual):
    d = PLAN["rounding"]
    require(len(q) == len(x) == len(u) == 12 and np.min([q, x, u]) > d, "Months")
    lo, hi = 10 * (x - d) / (q + d), 10 * (x + d) / (q - d)
    require(np.all(lo <= u + d) and np.all(hi >= u - d), "Row precision")
    q0, x0, u0 = annual
    require(max(abs(q.sum() - q0), abs(x.sum() - x0)) <= 13 * d
            and abs(10 * x0 / q0 - u0) <= d, "Annual precision")
    return {"annual": annual, "monthly_tonnes": float(q.sum()), "monthly_amount_10k": float(x.sum()),
            "max_discrepancy_per_kg": float(np.abs(10 * x / q - u).max())}


def purchased(path, s):
    import pdfplumber
    require("上海有色网" in s[2] and all(t in s[3] for t in ["1-4月", "提前锁定", "分批发货", "预付款", "每张订单"])
            and "放弃了部分大额订单" in s[6], "Recheck company explanation")
    with pdfplumber.open(path) as pdf:
        tables = pdf.pages[1].extract_tables()
    months, q, x, u = [[re.sub(r"\s+", "", y).replace(",", "") for y in row] for row in tables[1]]
    require(months == [f"{n}月" for n in range(1, 13)], "Order")
    q, x, u = [np.array(y, dtype=float) for y in (q, x, u)]
    # The last market cell falls outside the ruled table in this edition.
    match = re.search(r"碳酸锂((?:\d{3}\.\d{2}){12})三元前驱体", s[2])
    z = np.array(re.findall(r"\d{3}\.\d{2}", match[1]), dtype=float)
    check = [float(re.sub(r"\s+", "", y)) for y in tables[0][2]]
    require(11 <= len(check) <= 12 and np.array_equal(z[:len(check)], check), "Market crosscheck")
    annual = [3025.27, 125460.78, 414.71]
    require("碳酸锂3,025.27125,460.78414.71" in s[5]
            and all("{:,.2f}".format(a) in s[2] for a in annual), "Annual crosscheck")
    return q, x, u, z, quality(q, x, u, annual)


def envelope(u, z, lag, variable):
    """Lower bound on the maximum monthly pricing gap with a common scale and intercept.

    Variable weights: outer interval for all convex mixtures, expanding both
    input and output for rounding. Fixed weights: nonnegative scale times weights.
    """
    idx = np.array(PLAN["common_months"]) - 1
    d = PLAN["rounding"]
    a = z[idx[:, None] - np.arange(lag + 1)]
    low, high = a - d, a + d
    if variable:
        low, high = low.min(1, keepdims=True), high.max(1, keepdims=True)
    n, m = low.shape
    ones = np.ones(n)
    A = np.vstack([np.c_[-high, -ones, -ones], np.c_[low, ones, -ones]])
    b = np.r_[-u[idx] + d, u[idx] + d]
    c = np.r_[np.zeros(m + 1), 1.]
    result = linprog(c, A, b, bounds=[(0, None)] * m + [(None, None), (0, None)], method="highs")
    require(result.success, "Pricing LP")
    y = result.ineqlin.marginals
    slack = c - A.T @ y
    require(max((A @ result.x - b).max(), y.max(), -slack.min(), abs(slack[m])) < 1.e-8, "Primal and dual")
    close(result.fun, b @ y, 1.e-8)
    below = (u[idx] + d < low.min(1))
    above = (u[idx] - d > high.max(1))
    return dict(gap=float(result.fun), dual=float(b @ y),
                outside_unadjusted=(idx[below | above] + 1).tolist())


def blocks(q, x, u, z):
    result = {}
    for key, k in [("early", slice(4)), ("later", slice(4, None)), ("year", slice(None))]:
        c = 10 * x[k].sum() / q[k].sum()
        ref = q[k] @ z[k] / q[k].sum()
        result[key] = dict(months=len(q[k]), tonnes=float(q[k].sum()), amount_10k=float(x[k].sum()),
                           cost=float(c), below_market=int(sum(u[k] < z[k])),
                           relative_shortfall=float(1 - c / ref), mae=float(np.mean(abs(u[k] - z[k]))))
    return result


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and v["quality"]["annual"] == [3025.27, 125460.78, 414.71], "Plan")
    r, t = v["terms"]["rj"], v["terms"]["trade1"]
    require(sum(r["gross_lot_percent"]) == 100 and t["reservation_10k"] == 8000
            and not t["on_schedule"] and all(k["prepared_tonnes"] is None for k in (r, t)), "Do not impute")
    close(r["advance_fraction"], r["prepayment_10k"] / r["value_10k"])
    close(r["value_10k"], r["price_10k_per_t"] * r["tonnes"])
    close(r["balance_if_fully_offset_10k"] + r["prepayment_10k"], r["value_10k"])
    a, b, y = (v["periods"][k] for k in ("early", "later", "year"))
    for k in ("months", "tonnes", "amount_10k", "below_market"):
        close(a[k] + b[k], y[k])
    close(y["amount_10k"], v["quality"]["monthly_amount_10k"])
    close(y["tonnes"], v["quality"]["monthly_tonnes"])
    for period in (a, b, y):
        close(period["amount_10k"] * 10 / period["tonnes"], period["cost"])
    require([a["months"], b["months"]] == [4, 8] and list(v["screen"]) == list(map(str, PLAN["lags"])),
            "Same periods")
    prev = {k: np.inf for k in ("fixed", "flexible")}
    for group in v["screen"].values():
        for key in prev:
            r = group[key]
            close(r["gap"], r["dual"])
            require(-1.e-10 <= r["gap"] <= prev[key] + 1.e-8, "Nested lag sets")
            prev[key] = r["gap"]
        require(prev["flexible"] <= prev["fixed"] + 1.e-8 and
                group["flexible"]["outside_unadjusted"] == group["fixed"]["outside_unadjusted"], "Nesting")
    return v


def run(base, out):
    private_directory(out)
    d = base / "夜间推进_20261223/预付与履约原件"
    trade = base / "排产时点_20261220/受托归属/原件/trade1.pdf"
    doc = terms(pages(d / "rj.pdf", "rj"), pages(trade, "trade1"))
    q, x, u, z, qc = purchased(d / "kh.pdf", pages(d / "kh.pdf", "kh"))
    screen = {str(k): dict(fixed=envelope(u, z, k, False), flexible=envelope(u, z, k, True))
              for k in PLAN["lags"]}
    v = dict(sha256_lf=fingerprints(FILES), plan=PLAN, quality=qc, terms=doc,
             periods=blocks(q, x, u, z), screen=screen)
    table = [dict(month=f"2022-{i+1:02d}", tonnes=q[i], ten_thousand_yuan=x[i],
                  unit_cost_yuan_kg=u[i], report_reference_yuan_kg=z[i]) for i in range(12)]
    return finish(out, validate(v), {"purchases.csv": table})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    opt = parser.parse_args()
    result = run(opt.base, opt.out)
    for k, pair in result["screen"].items():
        print(k, pair["fixed"]["gap"], pair["flexible"]["gap"])
    if opt.publish:
        write_json(OUT, result)
