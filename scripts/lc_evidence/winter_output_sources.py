"""Section 142. Private calendar checks, route panels, release clock and quote legs."""
from calendar import monthrange
from datetime import date, timedelta
import re

import numpy as np

from . import plan_vintages as pv
from .record import close, digest, mapped, measurement, months, read, require

ROUTES = ["sc", "mica", "salt"]
LEVELS = months("2024-05", "2025-04")
WINTER = months("2025-01", "2025-03")
JFM = np.array([LEVELS.index(m)-1 for m in WINTER])
# Article dates and retrieval digests. Unpaginated HTML uses section/paragraph locators.
SOURCES = {
    "cal23": ("2022-12-08", "二、春节", "e1b190814a54b00ed2ac7e8275245b9cf28889f5e27fbbdc9d467d59061e21a1"),
    "cal24": ("2023-10-25", "二、春节", "bb1584892b19d9ccd88c12cbf2b8453e9f7a29f420821ae5134f8abc5c143211"),
    "cal25": ("2024-11-12", "二、春节", "bcdada669c5538a6e176483fd03314753657bec73bd343544814f803dfed5a58"),
    "ruifu": ("2025-02-05", "山东瑞福锂业，吕延鹏", "815f603bb1cb62becf6abfa512656677105a412ec79c24f3542cfecb7f91b950"),
}
DATES = {"2023": ["01-21", "01-27"], "2024": ["02-10", "02-17"], "2025": ["01-28", "02-04"]}
HALF_T = 5.0
HALF_PP = .5


def holiday_counts(year):
    start, end = [date.fromisoformat(year+"-"+s) for s in DATES[year]]
    dates = [start+timedelta(days=i) for i in range((end-start).days+1)]
    return [sum(t.month == m for t in dates) for m in [1, 2, 3]]


def sources(root):
    from bs4 import BeautifulSoup

    files = {}
    for key, (issue, where, sha) in SOURCES.items():
        meta = root/(key+".json")
        require(digest(meta) == sha, "Calendar or press receipt")
        row = read(meta)
        raw = root/row["file"]
        require(digest(raw) == row["sha256"] and row["bytes"] == raw.stat().st_size and
                row["status"] == 200 and row["mime"].startswith("text/html"), "Article snapshot")
        page = BeautifulSoup(raw.read_bytes(), "lxml", from_encoding="utf8")
        body = re.sub(r"\s+", "", page.get_text())
        require(issue in body and page.title.get_text(strip=True) == row["title"], "Publication clock")
        if key == "ruifu":
            require(all(x in body for x in ("13:54:01", "副总经理吕延鹏", "300人", "碳酸锂生产线",
                          "1至2月份预计生产电池级碳酸锂4000吨", "都已经签订了订单")), "Order coverage")
        else:
            year = "20"+key[-2:]
            part = re.sub("（[^）]*）", "", body.split("二、春节：")[1].split("。")[0])
            (m, d, next_m, next_d, length), = re.findall(
                r"(\d+)月(\d+)日至(?:(\d+)月)?(\d+)日放假调休，共(\d+)天", part)
            require([f"{int(m):02}-{int(d):02}", f"{int(next_m or m):02}-{int(next_d):02}"] ==
                    DATES[year] and sum(holiday_counts(year)) == int(length) and
                    year+"年部分节假日" in row["title"], "Holiday dates")
        files[key] = dict(**row, posted=issue, locator=where, receipt_sha256=sha)
    return files


def days(m):
    return monthrange(*map(int, m.split("-")))[1]


def tonnes(tab, dates):
    return np.array([[float(tab[t][route+"_t"]) for route in ROUTES] for t in dates])


def robust_sign(lo, hi):
    require(lo <= hi, "Reversed interval")
    return "+" if lo > 0 else "-" if hi < 0 else "?"


def transitions(q, rate, length):
    """No capacity inference. Signed changes for printed tonnes and survey percentages."""
    q, rate, length = map(lambda a: np.asarray(a, float), (q, rate, length))
    require(q.shape == rate.shape == (2,) and length.shape == (2,) and min(q) > HALF_T and
            min(rate) > HALF_PP and max(rate) < 100-HALF_PP and min(length) >= 28, "Two levels")
    result = {}
    for tag, d in [("tonnes", np.ones(2)), ("daily", length)]:
        left, right = (q-HALF_T)/d, (q+HALF_T)/d
        result[tag] = robust_sign(left[1]-right[0], right[1]-left[0])
    result["survey"] = robust_sign(rate[1]-rate[0]-2*HALF_PP, rate[1]-rate[0]+2*HALF_PP)
    lo = (q-HALF_T)/(rate+HALF_PP)/length
    hi = (q+HALF_T)/(rate-HALF_PP)/length
    result["daily_per_rate"] = robust_sign(lo[1]-hi[0], hi[1]-lo[0])
    return result


def seasons(tab):
    comparisons, private = {}, []
    for y in DATES:
        # No December 2022 or cross-report January 2023 growth.
        seq = months("2023-02" if y == "2023" else str(int(y)-1)+"-12", y+"-03")
        issues = {tab[t]["report"] for t in seq}
        require(issues == {"TH2310B" if y == "2023" else "TH2603"} and
                len({tab[t]["report_date"] for t in seq}) == 1, "One publication per season")
        v = tonnes(tab, seq)
        length = np.array([days(t) for t in seq])
        rate = np.array([[float(tab[t][r+"_pct"]) for r in ROUTES] for t in seq])
        for i, t in enumerate(seq):
            a = tab[t]
            close(abs(v[i].sum()+float(a["recycle_t"])-float(a["paired_t"])),
                  abs(float(a["sum_gap_t"])))
            close(abs(float(a["sum_gap_t"])), float(t == "2023-03"))
            private.append(dict(month=t, report=a["report"], issue=a["report_date"], days=days(t),
                                total_t=float(a["paired_t"]), printed_gap_t=float(a["sum_gap_t"]),
                                recycle=float(a["recycle_t"]), **dict(zip(ROUTES, v[i])),
                                **{r+"_pct": u for r, u in zip(ROUTES, rate[i])}))
        total = v.sum(1)
        direction = {}
        for i, t in enumerate(seq[1:]):
            a = slice(i, i+2)
            cols = [transitions(v[a, j], rate[a, j], length[a]) for j in range(3)]
            direction[t] = {k: "".join(r[k] for r in cols) for k in cols[0]}
            direction[t]["combined"] = "".join(robust_sign((total[i+1]-3*HALF_T)/dd[1] -
                                                            (total[i]+3*HALF_T)/dd[0],
                                                            (total[i+1]+3*HALF_T)/dd[1] -
                                                            (total[i]-3*HALF_T)/dd[0])
                                                 for dd in [np.ones(2), length[a]])
        # Compare March with a two-month, day-weighted January–February average.
        rebound = None
        if len(seq) == 4:
            gross = total[-1]/length[-1] * length[1:3].sum()/total[1:3].sum()
            delta = v[-1]/length[-1]-v[1:3].sum(0)/length[1:3].sum()
            rebound = dict(change=float(gross-1.), shares=(delta/delta.sum()).tolist())
        comparisons[y] = dict(report=tab[seq[-1]]["report"], issue=tab[seq[-1]]["report_date"],
                              holidays=holiday_counts(y), direction=direction, march=rebound)
    return comparisons, private


def forecasts(base, tab):
    """Each comparison uses its own timestamp and denominator. Never infer an order date."""
    path = base/"排产时点_20261220/预告版本/原件"
    _, panel, log = pv.inputs(base, path)
    group = mapped(panel, "month")
    files = {r["id"]: r for r in read(pv.REF)["files"]}
    # Reconfirm the contemporaneous attribution separately from the date and number checks.
    texts, _ = pv.evidence(path)
    for k, terms in {
        "103116107": ["检修规划", "下游需求已有走弱迹象"],
        "103156523": ["代加工订单减少", "产线检修", "点火调配产线", "矿-盐端生产存良好恢复预期"],
        "103156212": ["检修周期", "2月自然天数仅有28天"],
        "103202896": ["产线检修结束", "复工复产", "下游需求逐渐回暖"],
        "103253731": ["检修结束", "持续爬产"],
    }.items():
        require(all(s in texts[k] for s in terms), "Source context "+k)
    clock, private = [], []
    for m in WINTER:
        row = group[m]
        prev = LEVELS[LEVELS.index(m)-1]
        pre = sorted([x for x in log if x["month"] == m and x["issue"][:7] < m], key=lambda x: x["issue"])
        require(pre and all(x["issue"][:7] == prev and x["lo"] == x["hi"] and
                            x["code"] in files for x in pre), "Premonth issue")
        f = np.array([pv.mid(t) for t in pre])
        close(f[0], row["first"])
        close(f[-1], np.log1p(row["pre_lo"]/100.))
        levels = [prev, m]
        q = tonnes(tab, levels).sum(1)
        all_q = np.array([float(tab[t]["paired_t"]) for t in levels])
        close(np.log(all_q[1]/all_q[0]), row["book"], 1.e-10)
        close(max(abs(q+np.array([float(tab[t]["recycle_t"]) for t in levels])-all_q)), 0.)
        d = np.log(days(m)/days(prev))
        require(tab[prev]["quote_date"] < pre[0]["issue"][:10] <= pre[-1]["issue"][:10] <
                tab[m]["quote_date"] < row["initial_at"][:10] < tab[m]["report_date"], "Date order")
        r = dict(month=m, before=tab[prev]["quote_date"], quote=tab[m]["quote_date"],
                 early_at=pre[0]["issue"], late_at=pre[-1]["issue"], release=row["initial_at"],
                 notices=[x["code"] for x in pre], early_approx=pre[0]["approx"])
        # Public, already archived percentage changes (not proprietary levels).
        for name, value in [("early", f[0]), ("late", f[-1]), ("release", row["initial"])]:
            r[name+"_pct"] = float(100*np.expm1(value))
            r[name+"_daily_pct"] = float(100*np.expm1(value-d))
        clock.append(r)
        private.append(dict(month=m, early=f[0], late=f[-1], release=row["initial"],
                            later=row["book"], routes=np.log(q[1]/q[0]), calendar=d))
    return clock, private


def quotes(base, tab, p, clock):
    """Separate the two partial months and the intervening quote jump on a common clock."""
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    daily = {r["date"]: float(r["P"]) for r in measurement(home, "daily_local.csv", "计算结果") if r["P"]}
    dates = sorted(daily)
    legs, detail = [], []
    for i, (prev, curr) in enumerate(zip(LEVELS[:-1], LEVELS[1:])):
        a, b = tab[prev]["quote_date"], tab[curr]["quote_date"]
        last = max(t for t in dates if t[:7] == prev)
        first = min(t for t in dates if t[:7] == curr)
        require(a < last < first < b and a[:7] == prev and b[:7] == curr, "Tenth endpoint")
        u = np.diff(np.log([daily[t] for t in (a, last, first, b)]))
        deflator = np.log(float(tab[prev]["cpi"])/float(tab[curr]["cpi"]))
        close(u.sum()+deflator, p[i], 5.e-10)
        legs.append(np.r_[u, p[i]-u.sum()])
        detail.append(dict(month=curr, start=a, last=last, first=first, end=b,
                           prev=u[0], jump=u[1], current=u[2], cpi=p[i]-u.sum()))
    for row in clock:
        t0, t1 = (row[key][:10] for key in ["early_at", "late_at"])
        row["previous_observed"] = max(t for t in dates if t < t0)
        row["next_observed"] = min(t for t in dates if t > t1)
        row["strict_between_dates"] = sum(t0 < t < t1 for t in dates)
    return np.array(legs), detail
