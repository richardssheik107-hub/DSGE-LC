"""Annual nameplates, quarterly production and inventory at a single brine producer.

Conditional E09 measurement tests only. No use of this producer's technology,
quantities or accounting wedges as inputs for the spodumene route. The capacity
and inventory screens are separate necessary tests, not a joint fitted path.
"""
import re
from calendar import isleap, monthrange
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import VERIFY, close, digest, mapped, read, require, rows

SUP = VERIFY / "lc_evidence_supplement_20261217.json"
FILES = [Path(__file__).resolve(), SUP]
# Ex post annual comparison only. Even a late upgrade gets a full year of credit.
REFERENCE = {2022: ("KD22FY", 30000), 2023: ("KD23FY", 40000),
             2024: ("KD24FY", 40000), 2025: ("KD25H", 41000)}
PAGES = [
    ("KD22Q1", 4, "一季报已表述3万吨，库存单位疑点保留", ["蓝科锂业拥有3万吨/年", "库存约0.37吨"]),
    ("YH22Q1", 1, "一季度产销旁证，不能重复计数", ["碳酸锂产量约0.7万吨", "销量约0.67万吨"]),
    ("KD22H", 15, "6月全线贯通，所述日产不能外推全年", ["2022年6月", "项目全线贯通", "1+2万吨/年", "日产量稳定在100吨以上"]),
    ("KD22FY", 20, "复核原有及新增批次", ["2022年6月全线贯通", "1+2万吨/年碳酸锂产能"]),
    ("KD22FY", 50, "技改增量为计划", ["现有3万吨碳酸锂", "技改及研发工作提升1万吨"]),
    ("YH23Q1", 1, "2023年5月24日活动，旁证一季度产销", ["2023年05月24日", "生产碳酸锂0.63万吨", "销售碳酸锂0.14万吨"]),
    ("YH23Q1", 2, "已有3万吨达产。另建4万吨基础锂盐项目不并入蓝科", ["3万吨碳酸锂达产达标", "启动新建了4万吨/年基础锂盐", "日产量已提升至100吨以上"]),
    ("KD23H", 12, "半年报称3万吨", ["蓝科锂业具备3万吨/年碳酸锂产能"]),
    ("KD23H", 23, "技改推进", ["积极推进提质稳产技术改造工程"]),
    ("KD23FY", 13, "技改已投运，装置4万吨，峰值不能当均值", ["技术改造工程完成并已投入运行", "4万吨/年碳酸锂产能装置", "最高日产量已突破140吨"]),
    ("KD24H", 12, "半年报4万吨", ["蓝科锂业具备4万吨/年碳酸锂产能"]),
    ("KD24FY", 19, "年报4万吨", ["蓝科锂业具备4万吨/年碳酸锂产能"]),
    ("KD25H", 9, "半年报4.1万吨，未据此指定投用月份", ["蓝科锂业具备4.1万吨/年碳酸锂产能"]),
]


def archive(home):
    from pypdf import PdfReader

    root = home / "缺口补采_20261217" / "企业生产补充"
    expected = read(SUP)["tables_read_or_catalogued"]

    def table(name):
        return rows(root/name, expected["企业生产补充/"+name])

    refs = mapped(table("01_来源与用途.csv"), "编号")
    raw = table("02_蓝科原始累计.csv")
    changes = mapped(table("03_蓝科单季差分.csv"), "季度")
    sequence = [f"{2022+i//4}Q{i%4+1}" for i in range(15)]
    require(list(changes) == [x["截至季度"] for x in raw] == sequence, "Missing disclosure")
    checks = list(PAGES)
    series = []
    for i, x in enumerate(raw):
        t = x["截至季度"]
        v = changes[t]
        key, unit = x["来源"], x["产销原单位"]
        require(unit in ("吨", "万吨") and key == v["当期文件"], "Source or units")
        tokens = ["蓝科锂业"]
        r = dict(t=t, year=int(t[:4]), source=key, page=int(x["页码"]))
        for col, name in (("产量", "p"), ("销量", "s")):
            text = x["累计"+col+"原值"]
            tokens.append(text+unit)
            factor = 10000 if unit == "万吨" else 1
            r[name] = float(Decimal(text)*factor)
            r[name+"h"] = float(Decimal("0.5").scaleb(Decimal(text).as_tuple().exponent)*factor)
            close(r[name], float(x["累计"+col+"吨"]))
            prev = series[-1] if i % 4 else {}
            close(r[name]-prev.get(name, 0), float(v[col+"吨"]))
            close(r[name+"h"]+prev.get(name+"h", 0), float(v[col+"半步界吨"]))
        r["inventory"] = int(x["期末库存吨"]) if x["期末库存吨"] else None
        require(v["期末库存吨"] == x["期末库存吨"] and (r["inventory"] is None) == (i < 2), "Stock coverage")
        if i >= 2:
            tokens.append(f"{r['inventory']/10000:.2f}万吨")
        checks.append((key, r["page"], t+"累计产销与可核对的期末库存", tokens))
        series.append(r)
    evidence = []
    for key in sorted({v[0] for v in checks}):
        meta = refs[key]
        path = (root/meta["文件"]).resolve()
        require(path.is_relative_to(root.resolve()) and digest(path)==meta["SHA256"], "Disclosure PDF")
        pdf = PdfReader(path)
        for k, page, note, terms in checks:
            if k != key:
                continue
            text = re.sub(r"[\s,]", "", pdf.pages[page-1].extract_text())
            require(all(t in text for t in terms), f"Unverified PDF page {k} {page}")
            evidence.append(dict(source=k, pdf_page=page, link_date=meta["链接日期"], check=note,
                                 url=meta["URL"], sha256=meta["SHA256"]))
    return series, evidence


def season(blocks):
    """Minimum sum of four common upper shares, with shared cumulative endpoints.

    Each block (year, scale, lows, highs) begins in Q1. For cumulative capacity
    D, every i<j requires D[j]-D[i] >= (low[j]-high[i])/scale. A longest path
    gives the minimum total. Sufficiency is checked by propagating the largest
    reachable cumulative output inside each box. Unobserved trailing quarters
    impose no output target.
    """
    edges = [[] for _ in range(5)]
    require(len(blocks) > 0, "Missing years")
    for year, scale, lows, highs in blocks:
        require(scale > 0 and 0 < len(lows) == len(highs) <= 4, "Dimensions")
        require(all(0 <= a <= b for a,b in zip(lows, highs)) and
                sorted(highs) == list(highs), "Cumulative bounds")
        for j, value in enumerate(lows, 1):
            for i in range(j):
                before = highs[i-1] if i else 0
                edges[j].append((i, max(0, value-before)/scale, year))
    total, paths = [0.], [[]]
    for j in range(1,5):
        i, gap, year = max(edges[j] or [(j-1, 0., None)], key=lambda e: total[e[0]]+e[1])
        total.append(total[i]+gap)
        paths.append(paths[i]+[dict(year=year, first=i+1, last=j, share=gap)])
    for _, scale, lows, highs in blocks:
        prior = 0
        for j, (low, high) in enumerate(zip(lows, highs), 1):
            prior = min(high, prior+scale*(total[j]-total[j-1]))
            require(low <= prior+1e-7, "Seasonal bound not attainable")
    return dict(min_factor=total[-1], feasible=bool(total[-1] <= 1+1e-12), certificate=paths[-1])


def capacity(series):
    quarters = []
    for i, r in enumerate(series):
        yr, k = r["year"], i%4
        source, cap = REFERENCE[yr]
        days = sum(monthrange(yr, 3*k+j)[1] for j in (1,2,3))
        previous = series[i-1] if k else {}
        floor = r["p"]-r["ph"]-previous.get("p",0)-previous.get("ph",0)
        annual = floor*(365+isleap(yr))/days
        quarters.append(dict(quarter=r["t"], pdf=r["source"], page=r["page"], days=days,
                             nameplate_source=source, annual_comparator_t=cap, output_floor_t=floor,
                             equal_annual_floor_t=4*floor, calendar_annual_floor_t=annual,
                             exceeds_equal=4*floor>cap, exceeds_calendar=annual>cap))

    def block(yr, multiplier=1):
        group = [v for v in series if v["year"] == yr]
        return (yr, REFERENCE[yr][1], [v["p"]-multiplier*v["ph"] for v in group],
                [v["p"]+multiplier*v["ph"] for v in group])

    return dict(
        reference_t={str(k): v[1] for k,v in REFERENCE.items()},
        over_calendar=[v["quarter"] for v in quarters if v["exceeds_calendar"]],
        over_equal=[v["quarter"] for v in quarters if v["exceeds_equal"]],
        separate={str(y): season([block(y)]) for y in REFERENCE},
        fixed_2024_2025={str(h): season([block(2024,h),block(2025,h)]) for h in (0,1,2,4,5)},
        scope="Annual comparators applied generously to whole years, never dated activation. "
              "No 2025Q4 constraint. A common seasonal allocation permits changing utilization. "
              "Factors multiply both nameplates. Keys are multiples of the printed half-step. "
              "Floors concern necessary service under Q<=K, not measured capacity or ramp speed."
    ), quarters


def stock(series):
    """Reconcile all stock changes under one value per printed cumulative number.

    e = delta inventory - production + sales. Positive e is unexplained stock.
    Each row of W restores quarterly flows from *year-to-date* amounts. Summing
    consecutive rows before taking absolute values cancels shared errors.
    """
    n = len(series)
    first = next(i for i,v in enumerate(series) if v["inventory"] is not None)
    require(n-first >= 2 and all(v["inventory"] is not None for v in series[first:]), "Stock coverage")
    delta = np.eye(n)
    for i,v in enumerate(series):
        if not v["t"].endswith("Q1"):
            require(i > 0 and v["year"] == series[i-1]["year"], "Year-to-date reset")
            delta[i,i-1] = -1
    y = np.array([v[k] or 0 for k in ("p","s","inventory") for v in series])
    half = np.array([v[k] for k in ("ph","sh") for v in series] + [0]*first + [50]*(n-first))
    q = delta[first+1:]
    W = np.c_[-q, q, np.diff(np.eye(n)[first:],axis=0)]
    t = [r["t"] for r in series[first:]]
    windows = []
    for i,j in combinations(range(len(t)),2):
        row = W[i:j].sum(axis=0)
        residual, tol = float(row@y), float(abs(row)@half)
        windows.append(dict(opening=t[i], closing=t[j], periods=j-i, gap_t=residual, allowance_t=tol,
                            minimum_abs_t=max(0.,abs(residual)-tol), required_multiple=abs(residual)/tol))
    # Independent LP feasibility and attainability checks. Error variables refer
    # to the original observations, without recoding the published levels.
    m = len(W)
    gap = W@y
    scales = W*half
    eq = np.c_[scales,-np.eye(m),np.eye(m)]
    free = [(0,None)]*m
    linear = np.r_[np.zeros(3*n),np.ones(2*m)]
    bounds = [(-1,1)]*(3*n)
    minimum = linprog(linear,A_eq=eq,b_eq=-gap,bounds=bounds+free+free)
    require(minimum.success, "Inventory minimization")
    close(minimum.fun,max(w["minimum_abs_t"] for w in windows))
    multiple = max(w["required_multiple"] for w in windows)
    check = linprog(np.zeros(3*n),A_eq=scales,b_eq=-gap,bounds=(-multiple,multiple))
    require(check.success, "Rounding threshold not attainable")
    alternatives = []
    for i in range(m):
        matrix = np.c_[scales,-np.eye(m)[:,i]]
        c = np.r_[np.zeros(3*n),1.]
        args = dict(A_eq=matrix,b_eq=-gap,bounds=bounds+[(None,None)])
        low = linprog(c,**args)
        require(low.status in (0,2), "Stock localization failed")
        if low.success:
            high = linprog(-c,**args)
            require(high.success, "Stock upper bound")
            alternatives.append(dict(quarter=t[i+1], low_t=float(low.fun), high_t=float(-high.fun)))
    failures = [w for w in windows if w["minimum_abs_t"] > 0]
    return dict(stock_levels=len(t), spans=len(windows), failures=len(failures),
                all_failures_cross_2024Q1=all(w["opening"]<"2024Q1"<=w["closing"] for w in failures),
                minimum_total_abs_t=float(minimum.fun), single_adjustment=alternatives,
                no_adjustment_required_multiple=multiple,
                scope="Overlapping spans are not independent observations. All endpoints use "
                      "closed half-step boxes. Stocks printed in 100-tonne increments have radius 50 t. "
                      "The discrepancy cannot be allocated to purchases, loss or a reporting error."
                ), windows


def build(home: Path):
    series, pages = archive(Path(home))
    capacity_stats, quarters = capacity(series)
    stock_stats, spans = stock(series)
    report = dict(route="Lanke, brine, all grades combined", quarters=len(series),
                  pdf_count=len({p["source"] for p in pages}),
                  pages=len({(p["source"],p["pdf_page"]) for p in pages}),
                  nameplate=capacity_stats, inventory=stock_stats,
                  notes="The 2022 Q1 filing already states 30 kt/y before June interconnection. "
                        "The 2023 H1 report describes technical upgrades in progress. "
                        "FY reports operation and 40 kt/y equipment. Do not add the separate "
                        "40 kt/y integrated basic lithium salt project. 2025 H1 reports 41 kt/y. "
                        "No monthly ramp, grade split, real-time availability or industry parameter.")
    return report, {"蓝科能力披露复核.csv": pages, "蓝科年度分摊检验.csv": quarters,
                    "蓝科库存跨期约束.csv": spans}
