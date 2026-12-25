"""Paired price layers and separate production, grade and hydroxide histories for section 343."""

import calendar
import math
from pathlib import Path
from statistics import fmean

from . import emp216_monthly as prior
from .record import ROOT, VERIFY, check_hashes, close, mapped, months, read, require, rows

DESIGN = ROOT / "references/lc_evidence_emp216_grade_20261225.json"
PLAN = read(DESIGN)
CERTS = {k: VERIFY / f"lc_evidence_{k}_20261225.json" for k in PLAN["sources"]}
FILES = list(dict.fromkeys([DESIGN, Path(__file__), *CERTS.values(), *prior.FILES]))
DATES = months("2020-01", "2026-06")
PRODUCTS = PLAN["products"]
MATCH = PLAN["calendars"]
DIRECT = {"atk_BI": "battery_industrial_atk", "wind_HB": "hydroxide_battery_wind"}


def source(where, doc, name):
    return rows(where / name, read(CERTS[doc])["local_sha256"][name])


def price_pair(left, right, permitted, cpi, bands=None):
    valid = sorted(left.keys() & right.keys() & permitted)
    row = dict(n=len(valid), first=None, last=None, left=None, right=None, gap=None, real_gap=None,
               common=None, spread=None, ratio_of_means=None, close_spread=None,
               low=None, high=None, quote_gap_positive=None, disjoint=None)
    if not valid:
        return row
    a, b = [[q[t] for t in valid] for q in (left, right)]
    require(min(a + b) > 0 and cpi > 0, "Positive prices")
    l, r = [list(map(math.log, v)) for v in (a, b)]
    mid = [(x+y)/2 for x, y in zip(l, r, strict=True)]
    s = [x-y for x, y in zip(l, r, strict=True)]
    low, high, disjoint = [], [], []
    if bands is not None:
        # Preserve each day's reported geometric mean while varying both prices inside their bands.
        for day, common, point in zip(valid, mid, s, strict=True):
            h, p, k, q = [math.log(bands[z][day]) for z in "HPKQ"]
            lo = 2 * max(h-common, common-q)
            hi = 2 * min(p-common, common-k)
            require(lo-1.e-12 <= point <= hi+1.e-12, "Price range")
            low.append(lo)
            high.append(hi)
            disjoint.append(int(h > q or k > p))
        row.update(low=fmean(low), high=fmean(high), disjoint=sum(disjoint))
    row.update(first=valid[0], last=valid[-1], left=fmean(a), right=fmean(b), gap=fmean(a)-fmean(b),
               real_gap=(fmean(a)-fmean(b))/cpi, common=fmean(mid)-math.log(cpi), spread=fmean(s),
               ratio_of_means=math.log(fmean(a)/fmean(b)), close_spread=s[-1],
               quote_gap_positive=sum(x > 0. for x in s))
    return row


def assemble(run, books):
    check_hashes(read(prior.OUT), prior.FILES)
    joint = mapped(source(run / "216联合A", "emp216_join", "calendar.csv"), "month")
    bank = source(run / "216A", "emp216", "matrix.csv")
    data, _ = prior.collect_old(books)
    for k in "BDEIRHPKQ":
        data[k] = {r["day"]: float(r[k]) for r in bank if r[k] != ""}
    day_set = {k: set(data[a]) & set(data[b]) for k, (a, b) in PRODUCTS.items()}
    day_buckets = {}
    for k, days in day_set.items():
        for t in sorted(days):
            day_buckets.setdefault((k, t[:7]), set()).add(t)
    feed = run.parent / "供给扩张_20261225"
    h = feed / "转产A/核验"
    series = mapped([r for r in source(h, "sc_switch", "bars.csv")
                     if r["issue"] == "EA20261221"], "month")
    wider = mapped([r for r in source(h, "sc_switch", "checks.csv") if r["pt"] == "0.5"], "month")
    supply = mapped(source(feed / "精矿A/核验", "sc_feed", "monthly.csv"), "month")
    ore = mapped(source(run / "入料A/核验", "emp_ore", "aligned.csv"), "month")
    prices, outputs = {}, {}
    for t in DATES:
        row = joint[t]
        cpi = float(row["inputs_cpi"] or row["market_cpi"])
        if row["inputs_cpi"] and row["market_cpi"]:
            close(cpi, float(row["market_cpi"]))
        for ref in [*PRODUCTS, *MATCH]:
            pair = ref.rsplit("_", 1)[0] if ref in MATCH else ref
            a, b = PRODUCTS[pair]
            selected = day_buckets.get((pair, t), set())
            if ref in MATCH:
                selected = selected & day_buckets.get((MATCH[ref], t), set())
            q = price_pair(data[a], data[b], selected, cpi, data if pair == "atk_BI" else None)
            if ref in DIRECT:
                prefix = "p216_" + DIRECT[ref]
                require(q["n"] == int(row[prefix+"_days"]), "Pair dates")
                if q["n"]:
                    close(q["spread"], float(row[prefix+"_log_ratio"]))
                    close(q["gap"], float(row[prefix+"_difference"]))
            q.update(axis_common=None, grade_axis=None, hydroxide_axis=None)
            if ref == "atk_BI" and t <= "2025-09":
                require(selected == day_buckets["atk_HB", t], "Three-way support")
                e, i, r = [fmean(math.log(data[k][z]) for z in sorted(selected)) for k in "EIR"]
                q.update(axis_common=(e+i+r)/3-math.log(cpi), grade_axis=e-i,
                         hydroxide_axis=r-(e+i)/2)
            prices[ref, t] = dict(month=t, pair=ref, **q)
        obs = dict(month=t, days=calendar.monthrange(*map(int, t.split("-")))[1], cpi=cpi,
                   grade_n=row["inputs_lc_output_total_t"], battery=row["inputs_lc_output_battery_grade_t"],
                   industry=row["inputs_lc_output_industrial_grade_t"],
                   primary=row["routes_primary_t"], sc=row["routes_sc_t"], mica=row["routes_mica_t"],
                   salt=row["routes_salt_t"], u_sc=row["routes_sc_pct"], u_mica=row["routes_mica_pct"],
                   u_salt=row["routes_salt_pct"], report=row["routes_report_date"], mine=ore.get(t, {}).get("mine"),
                   mine_mica=ore.get(t, {}).get("mine_mica"), hydro_balance=supply.get(t, {}).get("hydroxide_supply"),
                   smelt=None, smelt_low=None, smelt_high=None, caustic=None, chart_total=None, rate_compatible=None)
        if obs["primary"]:
            close(float(obs["primary"]), sum(float(obs[k]) for k in ("sc", "mica", "salt")))
        if t >= "2024-01":
            b = series[t]
            obs.update(smelt=float(b["smelt"]), caustic=float(b["caustic"]), chart_total=float(b["total"]))
            h0 = float(b["smelt_scale"])
            lo, hi = obs["smelt"] - h0, obs["smelt"] + h0
            if t in supply:
                w = wider[t]
                close(float(w["balance"]), float(obs["hydro_balance"]))
                caustic_half = float(b["caustic_scale"])
                q = float(w["balance"]) - obs["caustic"]
                lo, hi = max(lo, q-.5-caustic_half), min(hi, q+.5+caustic_half)
                close(lo, float(w["joint_low"]))
                close(hi, float(w["joint_high"]))
                obs["rate_compatible"] = w["joint_ok"]
            require(0 < lo <= obs["smelt"] <= hi, "Chart reading")
            obs.update(smelt_low=lo, smelt_high=hi)
        outputs[t] = obs
    return prices, outputs
