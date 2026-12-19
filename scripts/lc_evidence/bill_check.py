"""2026-12-19. What can be learned from bills, quote timing and plant switching?

Conditional measurement exercises. No DSGE equation, policy, original series
or calibration is changed. Only aggregated results may leave the private folder.
"""
import argparse
import json
from collections import defaultdict
from datetime import date
from math import sqrt
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.optimize import linprog

from . import bill_check_sources as src
from . import bill_check_stock as basis
from . import bill_check_jiuling as jiuling
from .record import (HERE, VERIFY, audit, check_hashes, close, doc, fingerprints, finish,
                     measurement, months, private_directory, read, require, rows)

PARENT = VERIFY / "lc_evidence_structure_20261219.json"
DISPATCH = VERIFY / "lc_evidence_dispatch_20261217.json"
PHASE = VERIFY / "lc_evidence_phase1_20261217.json"
RECEIPT = VERIFY / "lc_evidence_bill_check_20261219.json"
FILES = [HERE / "bill_check.py", HERE / "bill_check_sources.py", HERE / "bill_check_stock.py",
         HERE / "bill_check_jiuling.py", src.MANIFEST, PARENT,
         DISPATCH, PHASE, doc("measurement"), audit("anju"), audit("cost")]
BILLS = ("sichuan5", "national5", "alternative5", "last_friday5")
CALENDAR = months("2022-11", "2025-09")
UNITS = read(audit("anju"))["design_units_per_t"]
MISSING = {"2023-01": "naoh", "2024-01": "flat", "2024-02": "naoh", "2025-01": "naoh"}


def inputs(base):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    calendar = rows(base/"第二阶段_成本与排产/研究表/calendar.csv",
                    read(DISPATCH)["local_sha256"]["calendar.csv"])
    demand = rows(home/"第一阶段交付_20261217/联合观察.csv", read(PHASE)["local_sha256"]["联合观察.csv"])
    basket = rows(home/"实证准备_20261216/01_投入成本/五项水平.csv",
                  read(audit("cost"))["local_sha256"]["五项水平.csv"])
    daily = measurement(home, "报价与汇率逐日.csv")
    grouped = defaultdict(list)
    for d in daily:
        close(float(d["sc6_cny"]), float(d["sc6_usd"])*float(d["cny_per_usd"]), 1e-7)
        grouped[d["month"]].append(float(d["sc6_cny"]))
    for data in (calendar, demand, basket):
        require([r["month"] for r in data] == CALENDAR, "Dates")
    require(sorted(grouped) == CALENDAR and len({d["date"] for d in daily}) == len(daily), "Quotes")
    for c, a, b in zip(calendar, demand, basket, strict=True):
        m = c["month"]
        close(float(b["ore"]), UNITS["矿石干重"]*fmean(grouped[m]), 1e-6)
        close(float(b["cpi"]), float(a["cpi"]))
        if m in MISSING:
            require(not b[MISSING[m]] and not c["t_level"], "Missing inputs changed")
        else:
            known = sum(float(b[x]) for x in ("ore", "naoh", "local_acid", "ash", "flat"))
            close(known, float(b["sichuan5"]), 1e-6)
            for k in BILLS:
                margin = (float(a["monthly_spot"])-float(b[k]))/float(b["cpi"])
                close(margin, 10000*float(c["level_gap_"+k]), 1e-6)
    return calendar, demand, basket, daily


def concentration(data, target_half=.5, reference_half=.5):
    """Lower bound on peak quote weight relative to equal weights.

    One unknown common price multiplier. For a fixed peak bound r/n, the
    cheapest and dearest admissible averages load cheapest/dearest dates first.
    Cross-check the monotone intersection by an LP in inverse multiplier.
    """
    targets = np.asarray([q for q, _ in data], dtype=float)
    series = [np.sort(np.asarray(p, dtype=float)) for _, p in data]
    require(len(targets) > 0 and min(targets) > target_half >= 0
            and all(len(x) and min(x) > reference_half >= 0 for x in series),
            "Targets and prices")

    def intersection(r):
        low, high = 0., np.inf
        for t, p in zip(targets, series, strict=True):
            u = r/len(p)
            w = np.maximum(0., np.minimum(u, 1-u*np.arange(len(p))))
            lo, hi = float(w@p)-reference_half, float(w@p[::-1])+reference_half
            low, high = max(low, (t-target_half)/hi), min(high, (t+target_half)/lo)
        return low, high

    left, right = 1., float(max(map(len, series)))
    a, b = intersection(right)
    require(a <= b, "Even unrestricted support has no common scale")
    for _ in range(48):
        mid = (left+right)/2
        a, b = intersection(mid)
        if a <= b:
            right = mid
        else:
            left = mid
    # weights, inverse multiplier, r
    n = sum(map(len, series))
    X = np.zeros((n+2*len(targets), n+2))
    rhs = np.r_[np.zeros(n), np.full(2*len(targets), reference_half)]
    eq = np.zeros((len(targets), n+2))
    j = 0
    for i, (t, p) in enumerate(zip(targets, series, strict=True)):
        idx = slice(j, j+len(p))
        X[idx, idx], X[idx, -1] = np.eye(len(p)), -1./len(p)
        X[n+2*i, idx], X[n+2*i, -2] = p, -(t+target_half)
        X[n+2*i+1, idx], X[n+2*i+1, -2] = -p, t-target_half
        eq[i, idx] = 1.
        j += len(p)
    result = linprog(np.r_[np.zeros(n+1), 1.], A_ub=X, b_ub=rhs, A_eq=eq,
                     b_eq=np.ones(len(targets)), method="highs")
    require(result.success and result.x[-2] > 0, "Peak weight program")
    close(result.fun, right, 1e-6)
    return right


def supplier_windows(prices, daily):
    """Independent dollar quote support; no exact alignment with shipment dates assumed."""
    records, future = [], defaultdict(list)
    for row in prices:
        period = row["period"]
        if period == "2022Q4":
            continue  # October not in the frozen daily file.
        start = CALENDAR.index(period[:4]+"-"+str(3*int(period[-1])-2).zfill(2))
        for offset in (-2, -1, 0, 1, 2):
            grid = CALENDAR[start+offset:start+offset+3]
            if len(grid) < 3:
                continue
            series = [float(d["sc6_usd"]) for d in daily if d["month"] in grid]
            require(min(series) > .5, "SC6 prices")
            for rule in ("reported", "final_if_known"):
                target = row["reported"] if rule == "reported" else row["final"] or row["reported"]
                if offset == 1:
                    future[rule].append((target, series))
                lo, hi = (target-.5)/(max(series)+.5), (target+.5)/(min(series)-.5)
                records.append(dict(period=period, version=rule, source=row["key"], page=row["page"],
                                    offset=offset, target_usd_t=target, n=len(series),
                                    min_daily=min(series), max_daily=max(series), mean_daily=fmean(series),
                                    outside=not lo <= 1 <= hi, scale_low=lo, scale_high=hi))

    def minimum_factor(rr):
        # Even arbitrary within-quarter weights have to satisfy these support bounds.
        lo = max(x["scale_low"] for x in rr)
        hi = min(x["scale_high"] for x in rr)
        return max(1., sqrt(lo/hi))

    info = {}
    for version in ("reported", "final_if_known"):
        info[version] = {}
        for grid in ("all", -2, -1, 0, 1, 2):
            offset = 0 if grid == "all" else grid
            part = [r for r in records if r["offset"] == offset and r["version"] == version
                    and (grid == "all" or r["period"] < "2025Q3")]
            require(len(part) == (11 if grid == "all" else 10), "Supplier coverage")
            sub = [minimum_factor(part[:i]+part[i+1:]) for i in range(len(part))]
            info[version][str(grid)] = dict(n=len(part), outside=sum(x["outside"] for x in part),
                                           minimum_factor=minimum_factor(part),
                                           minimum_leave_one=min(sub))
        info[version]["1"]["minimum_peak_multiple"] = concentration(future[version])
    return info, records


def missing_bounds(cal, demand, basket):
    """Conditional sign checks, not imputations. No point value for an unreported month."""
    columns = ("ore", "naoh", "local_acid", "ash", "flat")
    limits = {k: [f(float(b[k]) for b in basket if b[k]) for f in (min, max)]
              for k in set(MISSING.values())}
    bands = []
    for m, c, a, b in zip(CALENDAR, cal, demand, basket, strict=True):
        unknown = [k for k in columns if not b[k]]
        require(unknown == ([MISSING[m]] if m in MISSING else []), "Missing field")
        other = sum(float(b[k]) for k in columns if b[k])
        low, high = limits[unknown[0]] if unknown else (0., 0.)
        pi = float(b["cpi"])
        raw = float(a["monthly_spot"])-other
        bands.append(dict(month=m, missing=MISSING.get(m, ""), cost_lo=(other+low)/pi,
                          cost_hi=(other+high)/pi, g_lo=(raw-high)/pi, g_hi=(raw-low)/pi,
                          u=c["util_pct"]))
    extra = []
    for i, (a, b) in enumerate(zip(bands, bands[1:])):
        if not (a["missing"] or b["missing"]):
            continue
        lo, hi = b["cost_lo"]-a["cost_hi"], b["cost_hi"]-a["cost_lo"]
        left, right = b["g_lo"]-a["g_hi"], b["g_hi"]-a["g_lo"]
        case = "no_pair"
        if a["u"] and b["u"]:
            diff = float(b["u"])-float(a["u"])
            if diff == 0:
                case = "tied_display"
            elif min(diff*left, diff*right) > 0:
                case = "same"
            elif max(diff*left, diff*right) < 0:
                case = "opposite"
            else:
                case = "undetermined"
        extra.append(dict(start=CALENDAR[i], end=CALENDAR[i+1], dcost_lo=lo, dcost_hi=hi,
                          dgap_lo=left, dgap_hi=right, cost_signed=lo*hi > 0, gap_signed=left*right > 0,
                          load_gap=case))
    return (dict(original_levels=len(cal)-len(MISSING), months_missing=MISSING,
                 affected_differences=len(extra), signed_cost=sum(r["cost_signed"] for r in extra),
                 signed_gap=sum(r["gap_signed"] for r in extra),
                 load_contrasts={k: sum(x["load_gap"] == k for x in extra)
                                 for k in ("same", "opposite", "undetermined", "no_pair", "tied_display")},
                 assumption="Each omitted component lies in its own observed nominal support. "
                            "No observations added or published series reconstructed."), bands, extra)


def bounds(gaps, u):
    """Smallest omitted range under common vs freely varying quote-month shares.

    Each column of gaps is spot less inputs, using a particular ore quote lag.
    For a strictly ordered pair of reported utilization bands, lower utilization
    cannot have higher fitted price. Only the positive excess matters.
    """
    g = np.asarray(gaps, dtype=float)
    n, k = g.shape
    require(len(u) == n and np.all(np.isfinite(g)), "Gap shape")
    ii, jj = np.where(np.less.outer(u, u))
    require(len(ii), "No ordered pairs")
    contrasts = g[ii]-g[jj]
    # C_j w <= R, w in simplex. Certify against a mixture of binding comparisons.
    sol = linprog(np.r_[np.zeros(k), 1.], A_ub=np.c_[contrasts, -np.ones(len(ii))],
                  b_ub=np.zeros(len(ii)), A_eq=[np.r_[np.ones(k), 0]], b_eq=[1.], method="highs")
    require(sol.success, "Common timing LP")
    dual = -sol.ineqlin.marginals
    require(dual.min() >= -1e-7 and dual.sum() <= 1+1e-7, "Dual mass")
    common = max(0., float(np.max(contrasts @ sol.x[:k])))
    close(common, float(sol.fun), .00001)
    close(common, max(0., float(np.min(dual @ contrasts))), .00001)
    # Free shares per month produce the interval [min,max] of each row.
    # A cumulative maximum of earlier lower bounds can exceed the next upper
    # endpoint by at most R. Verify with a separate interval LP.
    low, high = g.min(axis=1), g.max(axis=1)
    free = max(0., float(np.max(low[ii]-high[jj])))
    A = np.eye(n)[ii]-np.eye(n)[jj]
    check = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[A, -np.ones(len(ii))],
                    b_ub=np.zeros(len(ii)), bounds=list(zip(low, high))+[(0., None)], method="highs")
    require(check.success, "Independent monthly interval LP")
    close(free, check.fun, .00001)
    observed = max(0., float(max(contrasts[:, 0])))
    require(free <= common+.00001 and common <= observed+.00001, "Nested ranges")
    return dict(observed=observed, common=common, month_specific=free,
                timing_witness="|".join(format(x, ".12g") for x in sol.x[:k]))


def pair_shift(aug, sep):
    """Minimum total variation of the month-to-month quote weight change.

    Holding shares unchanged, minimum gap is min_i(A_i - B_i). A fraction d of
    the mass moved independently gives d*(min A - max B). Both extrema can be
    achieved simultaneously. Verify the overlap argument with an L1 program.
    """
    a, b = np.asarray(aug), np.asarray(sep)
    common, free = float(min(a-b)), float(min(a)-max(b))
    if common <= 0:
        target = 0.
    elif free > 0:
        target = None
    else:
        target = common/(common-free)
    k = len(a)
    I = np.eye(k)
    A = np.vstack([np.c_[I, -I, -I], np.c_[-I, I, -I], np.r_[a, -b, np.zeros(k)]])
    E = np.kron(np.eye(2, 3), np.ones(k))
    check = linprog(np.repeat([0., 0., .5], k), A_ub=A, b_ub=np.zeros(2*k+1),
                    A_eq=E, b_eq=np.ones(2), method="highs")
    if target is None:
        require(check.status == 2, "Infeasible pair")
    else:
        require(check.success, "Mixing program")
        close(float(check.fun), target, 1e-7)
    return dict(min_same=common, min_free=free, required_tv=target)


def span(rr, key):
    return [float(f(x[key] for x in rr)) for f in (min, max)]


def timing(cal, basket):
    """Current nominal non-ore inputs. Historical nominal ore valued in current CPI."""
    u = [float(c["util_pct"]) if c["util_pct"] else None for c in cal]
    ore = [float(b["ore"]) for b in basket]
    cpi = [float(b["cpi"]) for b in basket]
    n = len(cal)
    selected = [i for i in range(n) if u[i] and cal[i]["level_gap_sichuan5"]]
    require(len(selected) == 29 and min(selected) >= 3 and u[-1]-u[-2] > 1, "Target comparison")
    output, pair, summary = [], [], {}
    for window, start in (("all", "2022-11"), ("from_2024", "2024-01"), ("2025", "2025-01")):
        use = [i for i in selected if CALENDAR[i] >= start]
        summary[window] = {}
        for end_lag in (2, 3):
            records = []
            for bill in BILLS:
                g = np.array([[10000*float(cal[i]["level_gap_"+bill])+(ore[i]-ore[i-l])/cpi[i]
                               for l in range(end_lag+1)] for i in use])
                result = bounds(g, [u[i] for i in use])
                records.append(dict(window=window, n=len(use), last_quote_lag=end_lag, bill=bill, **result))
                if window == "2025":
                    info = pair_shift(*g[-2:])
                    intensity = UNITS["天然气"]
                    # Stress contrast across two industrial tariff classes. Not a price change.
                    relief = intensity*(3.20/cpi[-2]-2.13/cpi[-1])
                    pair.append(dict(bill=bill, last_quote_lag=end_lag,
                                     gaps_by_pure_lag="|".join(format(x, ".12g") for x in g[-2]-g[-1]),
                                     **info, required_real_gas_drop=max(0., info["min_same"])/intensity,
                                     after_two_tariffs=max(0., info["min_same"]-relief)))
            output.extend(records)
            frozen = read(PARENT)["load"]["windows"][window]
            observed = span(records, "observed")
            for x, y in zip(observed, frozen["range"], strict=True):
                close(x/1e4, y, 1e-8)
            summary[window][str(end_lag)] = dict(n=len(use), observed=observed,
                fixed_mix=span(records, "common"), free_mix=span(records, "month_specific"))
    for k in (2, 3):
        rr = [x for x in pair if x["last_quote_lag"] == k]
        summary[f"aug_sep_{k}"] = {key: span(rr, key) for key in
                                   ("min_same", "min_free", "required_tv",
                                    "required_real_gas_drop", "after_two_tariffs")}
    return summary, output, pair


def reference_months(m):
    """2023 previous calendar quarter, from 2024 previous month. No partial quarter."""
    j = CALENDAR.index(m)
    if "2023-04" <= m <= "2023-12":
        anchor = j-(int(m[-2:])-1) % 3
        return CALENDAR[anchor-3:anchor]
    if m >= "2024-01":
        return CALENDAR[j-1:j]
    return []


def budget(cal, basket):
    """Illustrative effect of site/group percentage changes on an engineering bill."""
    results = []
    for c, b in zip(cal, basket, strict=True):
        if c["month"] < "2025-01" or not c["level_gap_sichuan5"]:
            continue
        # If 2025 domestic averages were applied to design quantities every month.
        for k in BILLS:
            acid = "acid" if k == "national5" else "local_acid"
            delta = (.1929*float(b["naoh"])+.0366*float(b[acid]))/float(b["cpi"])
            results.append(dict(month=c["month"], bill=k, relief=delta,
                                adjusted_gap=10000*float(c["level_gap_"+k])+delta))
    require(len(results) == 32, "2025 inputs")
    pairs = []
    for k in BILLS:
        a, b = [r for r in results if r["bill"] == k][-2:]
        pairs.append(dict(effect=a["relief"]-b["relief"], gap=a["adjusted_gap"]-b["adjusted_gap"]))
    return dict(chemical_relief=span(results, "relief"), pair_change=span(pairs, "effect"),
                pair_after=span(pairs, "gap"), plant_gas_vs_budget_2024=-.15,
                domestic_naoh_vs_budget_2025=-.1929, domestic_acid_vs_budget_2025=-.0366,
                assumption="Annual company changes vs budget applied to engineering design only as "
                           "stress cases. The actual budget coefficients are not known."), results


def clock(cal, basket, daily):
    """Single SC6 series instead of four benchmarks. This is not Talison's actual contract price."""
    incoming, obs = {}, []
    for c, b in zip(cal, basket, strict=True):
        m = c["month"]
        months_used = reference_months(m)
        if not months_used:
            continue
        quotes = [float(d["sc6_usd"]) for d in daily if d["month"] in months_used]
        fx = fmean(float(d["cny_per_usd"]) for d in daily if d["month"] == m)
        amount = UNITS["矿石干重"]*fx*fmean(quotes)
        incoming[m] = amount
        if not c["level_gap_sichuan5"]:
            continue
        for k in BILLS:
            before = 10000*float(c["level_gap_"+k])
            change = (float(b["ore"])-amount)/float(b["cpi"])
            alt = before+change
            obs.append(dict(month=m, bill=k, basis="|".join(months_used), quote_count=len(quotes),
                            nominal_ore=amount, spread=before, alternative=alt, gap_change=change,
                            sign_change=(before*alt < 0), load=float(c["util_pct"])))
    summary = {}
    for years in ("2023", "2024", "2025"):
        rec = [x for x in obs if x["month"].startswith(years)]
        require(len(rec) == 4*{"2023": 9, "2024": 10, "2025": 8}[years], "Clock dates")
        summary[years] = dict(n=len(rec)//4, spread_change=span(rec, "gap_change"),
                              sign_flips_by_bill={k: sum(x["sign_change"] for x in rec if x["bill"] == k)
                                                  for k in BILLS})
    return summary, obs, incoming


def stock(cal, basket, incoming):
    """Keep January's inventory transition even with the missing caustic soda price."""
    use = [i for i, c in enumerate(cal) if c["month"].startswith("2025")]
    pi = [float(basket[i]["cpi"]) for i in use]
    load = [float(cal[i]["util_pct"]) for i in use]
    require(len(use) == 9 and not cal[use[0]]["level_gap_sichuan5"], "Jan is a state date")
    summary, cases, volumes = {}, [], []
    output = [float(cal[i]["output"]) for i in use]
    for name, discount in (("clock", 1.), ("discount", .95)):
        z = [discount*incoming[CALENDAR[i]] for i in use]
        opening = [discount*incoming[m] for m in months("2024-01", "2024-12")]
        for k in BILLS:
            net = np.asarray([10000*float(cal[i]["level_gap_"+k])+float(basket[i]["ore"])/pi[j]
                              if cal[i]["level_gap_"+k] else np.nan for j, i in enumerate(use)])
            direct = net-z/np.array(pi)
            ii, jj = np.where(np.less.outer(load[1:], load[1:]))
            for initial, start in (("dec", (opening[-1], opening[-1])), ("year", (min(opening), max(opening)))):
                use_case = basis.carry(z, start, pi, net, output)
                volumes.append(dict(rule=name, bill=k, opening=initial, **use_case))
                for split in (False, True):
                    for pair in (True, False):
                        raw = (direct[-2]-direct[-1] if pair else max(direct[ii+1]-direct[jj+1]))
                        result = basis.minimum(z, start, pi, net, load, split, pair)
                        require(result["minimum"] <= max(0., raw)+1e-5, "Full reset is feasible")
                        label = "_".join([initial, "split" if split else "first", "pair" if pair else "all"])
                        cases.append(dict(rule=name, bill=k, case=label, raw=float(raw), **result))
        part = [x for x in cases if x["rule"] == name]
        summary[name] = dict(no_inventory_pair=span([x for x in part if x["case"].endswith("pair")], "raw"),
                             no_inventory_all=span([x for x in part if x["case"].endswith("all")], "raw"),
                             by_case={key: span([x for x in part if x["case"] == key], "minimum")
                                      for key in sorted({x["case"] for x in part})},
                             certified_programs=sum(x["branches"] for x in part))
    for name, result in summary.items():
        result["min_may_stock"] = {start: {k: span([v for v in volumes if v["rule"] == name
                                                    and v["opening"] == start], k)
                                           for k in ("min_share_3m", "min_vs_aug", "min_vs_may")}
                                   for start in ("dec", "year")}
    return summary, cases, volumes


def conversion(annual, cal):
    """A conditional reconciliation of time-weighted capacities, not observed monthly supply.

    Even if the new line was included in the aggregate survey, the survey dates
    of inclusion and the effective capacity contribution are not supplied.
    """
    a = annual[-1]
    days = (date(2026, 1, 1)-date(2025, 1, 1)).days
    inactive = (date(2026, 1, 1)-date(2025, 6, 17)).days
    possible = (date(2026, 1, 1)-date(2025, 8, 1)).days
    require((days, inactive, possible) == (365, 198, 153), "Switch dates")
    close(a["oh_capacity"], 30000-15000*inactive/days, .005)
    annual_lc = (a["lc_capacity"]-15000)*days/possible
    close(annual_lc, 12750., .013)
    q0, q1 = [float(c["output"]) for c in cal[-2:]]
    u0, u1 = [float(c["util_pct"])/100 for c in cal[-2:]]
    cases = []
    for basis, da, db in (("day", 31/days, 30/days), ("month", 1/12, 1/12)):
        # Favor the largest possible switched-line output given annual display precision.
        rated = annual_lc + .005*days/possible
        ca, cb = rated*da, rated*db
        for label, left, right in (("display", u0, u1), ("favorable_limit", u0+.005, u1-.005)):
            rem0, rem1 = q0/left-ca, q1/right-cb
            require(min(rem0-q0, rem1-q1) > 0, "Remainder of sector")
            # Strongest possible attenuation: no output from this line in Aug, full in Sep.
            lo = 100*((q1-cb)/rem1-q0/rem0)
            need = q1-q0*rem1/rem0
            max_august = q0-(q1-cb)*rem0/rem1
            require((lo > 0) == (need > cb), "Utilization threshold")
            cases.append(dict(basis=basis, rounding=label, aug_cap=ca, sep_cap=cb,
                              minimum_remaining_rise_pp=lo, sep_required_if_aug_zero=need,
                              aug_max_if_sep_full=max_august, can_erase=lo <= 0,
                              share_of_increment_max=cb/(q1-q0), aggregate_increment_t=q1-q0))
    return dict(no_production_days=inactive-possible, days_after_start=possible,
                conditional_converted_annual=annual_lc,
                conditional_ratio=annual_lc/15000,
                full_sep_increment_share_upper=max(x["share_of_increment_max"] for x in cases),
                remaining_change_min_pp={k: span([x for x in cases if x["rounding"] == k],
                                                   "minimum_remaining_rise_pp")
                                         for k in ("display", "favorable_limit")},
                scope="National survey inclusion and monthly output unknown. Uses reported levels "
                      "as if Q/U were survey capacity. Only the sensitivity, not a new K series."), cases


def run(base, raw):
    c, a, b, d = inputs(base)
    text = src.pages(raw)
    activity, lots = src.contracts(text)
    energy, annual = src.annual(text)
    gas, industrial = src.industrial(text)
    price = src.supplier(text)
    mixed, fuel, procurement = jiuling.review(text, d, concentration)
    coverage, levels, changes = missing_bounds(c, a, b)
    scoring, windows = supplier_windows(price, d)
    bill, ranges, pair = timing(c, b)
    switch, shifts = conversion(annual, c)
    chemical, charges = budget(c, b)
    pricing, reference, z = clock(c, b, d)
    stock_result, inventory, volumes = stock(c, b, z)
    tables = {
        "能源量与动力费.csv": annual, "未点价逐批核对.csv": lots, "同省化工气电价.csv": industrial,
        "供应方SC6季度.csv": price, "供应方日价区间.csv": windows,
        "缺项范围.csv": levels, "缺月前后方向.csv": changes, "计价窗口.csv": ranges,
        "八九月权重与燃气.csv": pair, "产线切换边界.csv": shifts,
        "国内预算偏差情景.csv": charges, "定价时点.csv": reference, "移动平均边界.csv": inventory,
        "五月原料存量与领用.csv": volumes,
        "九岭能源计量.csv": fuel, "九岭原料采购.csv": procurement,
    }
    info = dict(version="32A-bill-v2", parent="82109af6f6d36349a3cf9f28e767635087362f87",
                sha256_lf=fingerprints(FILES), files_checked=len(src.SOURCES),
                distinct_content=len({s["sha256"] for s in src.SOURCES.values()}),
                public_pdf_count=sum(s["file"].endswith(".pdf") for s in src.SOURCES.values()),
                public_manifest="references/"+src.MANIFEST.name,
                units="2020-01 CNY per metric tonne of lithium carbonate for G and its range. "
                      "Gas threshold uses Anju design, 1414.5 cubic metres per tonne.",
                originals_replaced=False, lithium_monthly_gas_prices_added=0,
                complete_same_line_bills_added=0, estimation=False, sample_end=CALENDAR[-1],
                daily_dates=len(d), missing=coverage, supply_side=scoring, hebang=gas, issuer=activity,
                energy=energy, substitution=switch, timing=bill, jiuling=mixed,
                budget_stress=chemical, prior_quote_timing=pricing, moving_basis=stock_result,
                row_counts={k: len(v) for k, v in tables.items()})
    return info, tables


def verify():
    """Portable receipt checks. No assertion of a live refetch or local replay."""
    r = read(RECEIPT)
    check_hashes(r, FILES)
    require(not r["originals_replaced"] and not r["estimation"] and r["sample_end"] == CALENDAR[-1]
            and r["complete_same_line_bills_added"] == r["lithium_monthly_gas_prices_added"] == 0,
            "Scope changed")
    require(len(src.SOURCES) == r["files_checked"] and
            len({v["sha256"] for v in src.SOURCES.values()}) == r["distinct_content"], "Manifest")
    for k, v in src.SOURCES.items():
        require(len(v["sha256"]) == 64 and all(v[x] for x in
                ("url", "title", "dated", "frequency", "units", "role", "utc", "bytes")), k)
        require(v["file"].endswith(".pdf") == bool(v["pdf_pages"]), "Page list")
    require(r["row_counts"].keys() == r["local_sha256"].keys() and
            all(len(x) == 64 for x in r["local_sha256"].values()), "Private receipt")
    require(r["missing"]["months_missing"] == MISSING and
            r["missing"]["original_levels"]+len(MISSING) == len(CALENDAR), "Missing levels")
    for window in ("all", "from_2024", "2025"):
        for lag in ("2", "3"):
            w = r["timing"][window][lag]
            for obs, fixed, free in zip(w["observed"], w["fixed_mix"], w["free_mix"], strict=True):
                require(0 <= free <= fixed+1e-5 and fixed <= obs+1e-5, "Ordering")
    for a in r["moving_basis"].values():
        for label, val in a["by_case"].items():
            for i, v in enumerate(val):
                require(0 <= v <= a["no_inventory_"+label.split("_")[-1]][i]+1e-5, "Reset")
                for harder in (label.replace("year", "dec"), label.replace("split", "first"),
                               label.replace("pair", "all")):
                    require(v <= a["by_case"][harder][i]+1e-5, "Accounting restriction")
        require(a["min_may_stock"]["dec"]["min_share_3m"][0] >
                a["min_may_stock"]["year"]["min_share_3m"][1] > 0, "Inventory dependence")
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, help="Authorized project work folder")
    p.add_argument("--raw", type=Path, help="Frozen public files")
    p.add_argument("--out", type=Path, help="Fresh private output folder")
    p.add_argument("--download", action="store_true", help="Fetch public references only, into new --raw")
    args = p.parse_args()
    if not any(vars(args).values()):
        report = verify()
        print(f"Portable receipt only. {report['files_checked']} public file entries, no private replay.")
        return
    if not args.raw:
        p.error("Provide --raw")
    if args.download:
        src.download(private_directory(args.raw))
        return
    if not args.base or not args.out:
        p.error("Provide --base and --out for the local check")
    result, tables = run(args.base, args.raw)
    summary = finish(private_directory(args.out), result, tables)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
