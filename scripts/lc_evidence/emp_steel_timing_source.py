"""Immutable survey-vintage and daily LC inputs. Offline, no collection."""

import re
from calendar import monthrange
from decimal import Decimal as D
from pathlib import Path

from . import emp_validation as ev
from .record import ROOT, VERIFY, check_hashes, digest, mapped, months, read, require, rows

REG = ROOT / "references/lc_evidence_emp_steel_timing_20261225.json"
PLAN = read(REG)
LC, LFP = [months(*PLAN[k]) for k in ("lc", "lfp")]
CERT = {k: VERIFY / f"lc_evidence_{k}_20261225.json" for k in (
    "emp_steel", "emp_steel_demand", "forecast_extension", "emp_market", "emp_validation")}
FILES = list(dict.fromkeys([REG, *CERT.values(), *ev.FILES, Path(__file__)]))
DIRECT, LOGIN = "网页正文", "登录页正文核对"


def source(folder, cert, name, key):
    return mapped(rows(folder / name, read(CERT[cert])["local_sha256"][name]), key)


def shift(t, step):
    year, m = map(int, t.split("-"))
    y, i = divmod(12*year + m-1+step, 12)
    return f"{y:04}-{i+1:02}"


def days(t):
    return monthrange(*map(int, t.split("-")))[1]


def market(run):
    check_hashes(read(ev.OUT), ev.FILES)
    paths, urls = ev.archives(run / "后段核对来源A")
    base = run.parent / "第一阶段_产业依据与方程检验/研究复核"
    _, raw, checked = ev.market(base, paths, urls)
    codes = ev.OLD + ev.ADDED
    dates = sorted(set.union(*(set(raw[k]) for k in codes)))
    old = source(run / "市场A", "emp_market", "monthly.csv", "month")
    recent = source(run / "后段核对C", "emp_validation", "calendar.csv", "month")
    tenths = {}
    for t in LC:
        date = [d for d in dates if d[:7] == t][9]
        code = "LC" + shift(t, 1)[2:].replace("-", "")
        close, settle, ok = ev.lo.quote(raw[code][date])
        for subset in (old, recent):
            if t in subset:
                r = subset[t]
                require(r["day"] == date and r["contract"] == code and
                        float(r["close"]) == close and float(r["settle"]) == settle, "Tenth quote mismatch")
        tenths[t] = dict(contract=code, tenth=date, ok=ok)
    return dates, tenths, raw, checked


def late_precision(steel):
    from bs4 import BeautifulSoup

    listing = steel / "文件清单.sha256"
    require(digest(listing) == read(CERT["emp_steel"])["plan"]["bundle_sha256"], "First edition")
    hashes = {k: h for h, k in (line.split("  ", 1) for line in listing.read_text(encoding="utf8").splitlines())}
    def sheet(n, k):
        f = "研究表/" + n + ".csv"
        return mapped(rows(steel / f, hashes[f]), k)
    receipt, log = sheet("抓取索引", "来源"), sheet("登录核对", "来源")
    table = sheet("碳酸锂产量与排产", "统计月")
    data = {}
    for t in months("2026-06", "2026-11"):
        row = table[t]
        src = row["来源"]
        source0 = receipt[src]
        path = steel / source0["本地相对路径"]
        require(digest(path) == source0["SHA256"] == hashes[path.relative_to(steel).as_posix()], "LC article")
        if row["证据"] == DIRECT:
            soup = BeautifulSoup(path.read_text(encoding="utf8"), "html.parser")
            msg = "".join(p.get_text(strip=True) for p in soup.select("#article-content > p")
                          if "display:none" not in p.get("style", "").replace(" ", ""))
            printed = [re.search(label+r"为(\d+(?:\.\d+)?)万吨", msg)[1]
                       for label in ("调研产量", "调研国内排产")]
            require(soup.select_one(".publish-time").get_text(strip=True) == row["发布时点"], "LC clock")
        else:
            require(row["证据"] == LOGIN, "Unregistered release basis")
            printed = log[src]["核对值"].split(" / ")
        q, p = [D(v)*10000 for v in printed]
        require(q == D(row["调研产量吨"]) and p == D(row["下月计划吨"]) and shift(t, 1) == row["下月"],
                "Recover reported units")
        # For login records this is transcription precision only.
        hq, hp = (D("5000").scaleb(D(v).as_tuple().exponent) for v in printed)
        data[t] = dict(q=q, hq=hq, p=p, hp=hp, stamp=row["发布时点"], url=src, basis=row["证据"])
    return data


def signed(diff, half):
    return int(diff > half) - int(diff < -half)


def observation(k, t, prior, planned, actual, stamp, later, urls, basis, flags):
    q0, u0 = prior
    p, h = planned
    q, u = actual
    dd0, dd = days(shift(t, -1)), days(t)
    require(stamp < later and min(q0-u0, p-h, q-u) > 0, "Pair order or level")
    return dict(product=k, target=t, forecast=stamp, release=later, forecast_source=urls[0],
                actual_source=urls[1], plan_basis=basis[0], actual_basis=basis[1], flags=flags,
                direct=int(LOGIN not in basis), prior=q0, prior_half=u0, planned=p, plan_half=h,
                reported=q, actual_half=u, plan_delta=p-q0, plan_day_delta=p/dd-q0/dd0, gap=q-p,
                total_sign=signed(p-q0, h+u0), day_sign=signed(p*dd0-q0*dd, h*dd0+u0*dd),
                gap_sign=signed(q-p, h+u))


def surveys(run):
    lc = source(run / "钢联交叉B", "emp_steel", "survey.csv", "month")
    legacy = source(run.parent / "改期与市场_20261225/排产延续A/核验", "forecast_extension", "monthly.csv", "month")
    last = late_precision(run.parent / "钢联补充_20261225")
    lfp = source(run / "钢联需求B", "emp_steel_demand", "lfp.csv", "period")
    link = source(run / "钢联需求B", "emp_steel_demand", "plans.csv", "target")
    require(list(legacy) == LC[:11] and list(lc) == [*LC, "2026-12"] and not lc["2026-12"]["q_t"], "LC set")
    data = {}
    announced = {}
    for t, z in lc.items():
        announced["LC", t] = z["plan_time"]
        if t != LC[0]:
            prev = lc[shift(t, -1)]
            require(prev["actual_time"] == z["plan_time"] and prev["actual_src"] == z["plan_src"],
                    "Two vintages use same release")
        if t not in LC:
            continue
        prior = shift(t, -1)
        if t in legacy:
            b = legacy[t]
            require([b[k] for k in ("plan_reported", "reported", "plan_url", "source_url")] ==
                    [z[k] for k in ("plan_time", "actual_time", "plan_src", "actual_src")], "257 linkage")
            q0, h0, p, hp, q, hq = [D(b[k]) for k in ("prior_t", "prior_half_t", "planned_t", "plan_half_t",
                                                       "actual_t", "actual_half_t")]
        else:
            x, y = last[prior], last[t]
            require([x["stamp"], y["stamp"], x["url"], y["url"], x["basis"], y["basis"]] ==
                    [z[k] for k in ("plan_time", "actual_time", "plan_src", "actual_src", "plan_basis",
                                    "actual_basis")], "348 linkage")
            q0, h0, p, hp, q, hq = x["q"], x["hq"], x["p"], x["hp"], y["q"], y["hq"]
        require((p, q, q-p) == tuple(D(z[k]) for k in ("plan_t", "q_t", "gap_t")), "LC levels")
        if t != LC[0]:
            require(q0 == D(lc[prior]["q_t"]), "Prior observed within the same issue")
        flags = z["previous_flag"] or ("recycling_change" if int(z["same_sample_warning"]) else "")
        rec = observation("LC", t, (q0, h0), (p, hp), (q, hq), z["plan_time"], z["actual_time"],
                          (z["plan_src"], z["actual_src"]), (z["plan_basis"], z["actual_basis"]), flags)
        require(rec["direct"] == int(z["strict_open_pair"]), "LC status")
        data["LC", t] = rec
    require([t for t in link if link[t]["both_body"] == "True"] == LFP, "LFP direct set")
    for obs in lfp.values():
        t = obs["target"]
        announced["LFP", t] = obs["posted"]
        require(shift(t, -1) == obs["period"] and link[t]["lfp_time"] == obs["posted"]
                and link[t]["salt_plan_time"] == announced["LC", t], "Pair dates")
        if t not in LFP:
            continue
        y = lfp[t]
        require(obs["grade"] == y["grade"] == "body" and link[t]["report_time"] == y["posted"], "LFP tier")
        prior = D(obs["reported_t"]), D(obs["actual_half_t"])
        planned = D(obs["planned_t"]), D(obs["plan_half_t"])
        result = D(y["reported_t"]), D(y["actual_half_t"])
        data["LFP", t] = observation("LFP", t, prior, planned, result, obs["posted"], y["posted"],
                                    (obs["source"], y["source"]), ("body", "body"), "")
        require(data["LFP", t]["gap"] == D(link[t]["difference_t"]), "LFP execution")
    # The previous production number and the new forecast share one article. Only carry a
    # previous forecast discrepancy where the earlier plan itself is in this registered panel.
    for (product, t), row in data.items():
        earlier = data.get((product, shift(t, -1)))
        if earlier:
            require(earlier["actual_source"] == row["forecast_source"] and
                    earlier["release"] == row["forecast"] and earlier["reported"] == row["prior"],
                    "Co-released production and plan")
        row.update(co_released_month=shift(t, -1), previous_gap=earlier["gap"] if earlier else None,
                   previous_gap_sign=earlier["gap_sign"] if earlier else None,
                   bundled_next_target=shift(t, 1))
    return data, announced
