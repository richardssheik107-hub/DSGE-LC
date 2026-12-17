"""Observation eligibility for the fixed Dec-2026 data snapshot. No estimation."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from math import log
from pathlib import Path
from statistics import median

from . import contract_audit, vintage_audit
from .phase1_book import dictionary, workbook
from .record import (
    HERE, audit, close, doc, finish, fingerprints, intake, mapped, measurement,
    months, private_directory, read, require, rows,
)

PERIOD = months("2022-11", "2025-09")
CORE = months("2020-01", "2025-09")
ASOF = ("quote", "quote_inclusive", "month_end")
DELAYS = range(4)


def loaded(ex, directory, filename, key):
    return rows(ex / directory / filename, read(audit(key))["local_sha256"][filename])


def series(items, calendar):
    data = mapped(items, "month")
    require(list(data) == calendar, "Monthly calendar has shifted or is incomplete")
    return data


def available(day, cutoff, inclusive=False):
    """A missing source date never opens the information set."""
    if not day or not cutoff:
        return False
    d, end = date.fromisoformat(day), date.fromisoformat(cutoff)
    return d <= end if inclusive else d < end


def pair_flags(dates, index, cutoff, inclusive=False):
    # No wrapping to the final observation at the start. Never bridge an internal hole.
    current = index >= 0 and available(dates[index], cutoff, inclusive)
    return current, current and index > 0 and available(dates[index - 1], cutoff, inclusive)


def inputs(home):
    ex = home / "实证准备_20261216"
    q = series(measurement(home, "联合观察月表.csv"), PERIOD)
    e = series(loaded(ex, "23_信息时点与口径复核", "月度信息及口径.csv", "clock"), PERIOD)
    m = series(loaded(ex, "01_投入成本", "五项水平.csv", "cost"), PERIOD)
    u = series(measurement(home, "开工与产量.csv"), PERIOD)
    trades = series(loaded(ex, "42_贸易发布时点", "publication_dates.csv", "trade_dates"), CORE)
    hist = defaultdict(dict)
    for v in measurement(home, "开工率版本.csv"):
        if v["reliable_pair"] != "True":
            continue
        month, key = v["month"], v["key"]
        require(v["final_period"] == "True" and month < v["report"][:7], "Nonfinal survey")
        require(key not in hist[month], "Repeated survey")
        hist[month][key] = v
    return q, e, m, u, hist, trades


def background(home, trade):
    ref = series(measurement(home, "months_local.csv", "计算结果"), CORE)
    ctx = series(intake(home, "monthly_context.csv"), CORE)
    records = {}
    for t in CORE:
        p, c, a = ref[t], ctx[t], trade[t]
        close(float(p["lc_output_total_t"]), float(c["lc_output_t"]))
        close(float(c["M_t"]) - float(c["X_t"]), float(c["net_calc_t"]), 0.01)
        records[t] = dict(
            month=t, monthly_spot=p["lc_spot_cny_t"], quote_days=p["lc_spot_quote_days"],
            sc6_usd=p["sc6_cif_usd_t"], fx_fred=p["usd_cny_fred_exchus_monthly_avg"],
            book_t=p["lc_output_total_t"], installed_gwh=c["battery_install_gwh"],
            lfp_t=c["lfp_t"], ncm_t=c["ncm_reported_t"], stock_t=c["stock_t"],
            survey=c["inventory_on"], receipts_lots=c["warrants_lots"], receipt_date=c["warrants_on"],
            imports_t=c["M_t"], exports_t=c["X_t"], net_t=c["net_calc_t"], trade_source=c["trade_source"],
            cn_schedule=a["cn_schedule"], cn_posted=a["cn_actual_release"],
            un_first_mark=a["un_labeled_new"], rounded_report=a["secondary_rounded_quantity"],
            original_value_verified=a["historical_initial_value_verified"],
        )
    return records


def operating(ledger, q, e, m, u, hist, core):
    panel, masks = [], []
    for i, t in enumerate(PERIOD):
        v, s, c, f, g = ledger[t], q[t], e[t], m[t], u[t]
        require(c["Q"] == v["published_at"][:10] and bool(c["Q_levels"]) == (v["first_t"] is not None),
                "Production disclosure mismatch")
        require((s["report_key"], s["Q_same"], s["Q_SC"]) == (g["key"], g["total_t"], g["sc_t"]),
                "Survey version mismatch")
        require(v["book_t"] == int(core[t]["book_t"]) and v["case_t"] == int(s["Q_case"]),
                "Incompatible production series")
        close(float(s["P"]), float(core[t]["monthly_spot"]))
        close(float(s["P"]), float(c["monthly_P"]))
        close(float(f["cpi"]), float(s["cpi"]))
        require(bool(f["sichuan5"]) == bool(c["M"]) == bool(c["baseline_cost"]), "Cost coverage")
        require(c["MOFCOM_timestamp_verified"] == "False", "Reassess actual vintage availability")
        if c["M"]:
            require(c["M"] == max(c["P"], c["caustic"], c["acid"]) and c["acid"] == f["published"],
                    "Conditional input clock")
            val = sum(float(f[k]) for k in ("ore", "local_acid", "ash", "naoh", "flat"))
            close(val, float(f["sichuan5"]))
            close(val, float(c["baseline_cost"]))
        prior = PERIOD[i - 1] if i else None
        ok = bool(g["key"])
        residual = None
        if ok:
            row = hist[t][g["key"]]
            require(all(g[k] == row[k] for k in ("sc_t", "sc_pct", "total_t", "report", "util_pct")),
                    "Selected survey not in archive")
            close(float(s["U_SC"]) * 100, float(g["sc_pct"]))
            residual = sum(int(g[k]) for k in ("sc_t", "mica_t", "salt_t", "recycle_t")) - int(g["total_t"])
            require(residual == int(g["sum_minus_total_t"]), "Process sum residual changed")
        joint = bool(ok and prior and u[prior]["key"])
        require(joint == bool(s["dlog_Q_SC"]) == bool(s["dlog_U_SC"]), "Nonadjacent route pair")
        same = joint and u[prior]["key"] == g["key"]
        common = sorted(set(hist[t]) & set(hist[prior])) if joint else []
        national_opposite = utilization_opposite = flat_util = False
        if joint:
            old = u[prior]
            for k, label in [("sc_t", "dlog_Q_SC"), ("sc_pct", "dlog_U_SC")]:
                close(log(float(g[k]) / float(old[k])), float(s[label]))
            ds = int(g["sc_t"]) - int(old["sc_t"])
            du = int(g["sc_pct"]) - int(old["sc_pct"])
            dy = int(g["total_t"]) - int(old["total_t"])
            national_opposite = ds * dy < 0
            utilization_opposite, flat_util = ds * du < 0, ds != 0 and du == 0
        row = dict(
            month=t, book_t=v["book_t"], first_t=v["first_t"], published_at=v["published_at"],
            first_mom_pct=v["first_mom_pct"], case_t=v["case_t"], later_t=v["later_t"],
            paired_t=g["total_t"], report=g["key"], report_date=g["report"],
            sc_t=g["sc_t"], sc_pct=g["sc_pct"], mica_t=g["mica_t"], mica_pct=g["mica_pct"],
            salt_t=g["salt_t"], salt_pct=g["salt_pct"], recycle_t=g["recycle_t"],
            sum_gap_t=residual, Q_log=s["dlog_Q_SC"], U_log=s["dlog_U_SC"],
            Q_total_log=s["dlog_Q_same"], implied_status=g["sc_gap_status"],
            monthly_spot=s["P"], cpi=s["cpi"], cpi_date=c["P"], fx_daily_mean=s["mean_fx"],
            ore=f["ore"], acid=f["local_acid"], ash=f["ash"], naoh=f["naoh"], power=f["flat"],
            cost=f["sichuan5"], real_cost=float(f["sichuan5"])/float(s["cpi"]) if c["M"] else None,
            acid_review=f["acid_flag"], cost_floor=c["M"], acid_date=c["acid"], alkali_date=c["caustic"],
            cost_vintage_verified=False, contract=s["contract"], quote_date=c["B"], spot=c["day_P"],
            close=c["close"], settle=c["settle"], days_to_expiry=s["days_to_expiry"],
            stock_t=core[t]["stock_t"], survey=core[t]["survey"], net_t=core[t]["net_t"],
            trade_source=core[t]["trade_source"], lfp_t=core[t]["lfp_t"], installed_gwh=core[t]["installed_gwh"])
        prior_real = panel[-1]["real_cost"] if panel else None
        row["dlog_cost"] = log(row["real_cost"]/prior_real) if row["real_cost"] and prior_real else None
        if joint:
            close(log(float(g["total_t"])/float(old["total_t"])), float(row["Q_total_log"]))
        panel.append(row)
        mask = dict(month=t, paired=ok, route_change=joint, same_selected_report=same,
                    common_report="|".join(common), route_vs_total=national_opposite,
                    route_vs_util=utilization_opposite, util_flat=flat_util,
                    version_flip=v["book_case_flip"], incompatible_base=v["implied_base_conflict"],
                    fixed_quote=bool(c["B"]), cost_change=row["dlog_cost"] is not None)
        for k in DELAYS:
            use = joint and i > k and all(panel[i-j]["dlog_cost"] is not None for j in range(k+1))
            mask[f"through_{k}"] = use
            mask[f"through_{k}_B"] = use and bool(c["B"])
        masks.append(mask)
    return panel, masks


def cutoff_rows(records, hist, pairs):
    # Three information conventions on the same observations. Target values are never predictors.
    obs = []
    releases = [records[t]["M"] for t in PERIOD]
    for p in pairs:
        if p["status"] != "matched":
            continue
        t, day = p["month"], p["date"]
        i = PERIOD.index(t)
        require(i >= 4 and day[:7] == t, "Unexpected contract-month mapping")
        prev, current = PERIOD[i-1], records[t]
        require(current["Q"] == p["first_release"] and day < current["Q"], "Label precedes quote")
        if p["method"] == "10th":
            require(day == current["B"], "Different primary quote")
        for bucket in ASOF:
            cutoff = current["end"] if bucket == "month_end" else day
            inclusive = bucket != "quote"
            def seen(d):
                return available(d, cutoff, inclusive)
            def paired(k):
                return any(seen(v["report"]) for v in hist[k].values())
            last = [j for j in range(i) if seen(records[PERIOD[j]]["Q"])]
            j = max(last) if last else None
            latest = PERIOD[j] if j is not None else None
            eligible = cutoff < current["Q"]
            row = dict(month=t, method=p["method"], contract=p["contract"], day=day,
                       scenario=bucket, cutoff=cutoff, target_release=current["Q"],
                       target_unreleased=eligible, target_has_level=bool(current["Q_levels"]),
                       prev_growth=seen(records[prev]["Q"]), prev_level=seen(records[prev]["Q_levels"]),
                       current_route=paired(t), prev_route=paired(prev),
                       current_cpi_published=seen(current["P"]), last_published_month=latest,
                       previous_release=records[prev]["Q"],
                       days_since_previous=(date.fromisoformat(day)-date.fromisoformat(records[prev]["Q"])).days,
                       days_to_release=p["days_to_first_release"], full_cost_certified=False)
            for lag in DELAYS:
                level, change = pair_flags(releases, i-lag, cutoff, inclusive)
                row[f"M{lag}_possible"] = level
                row[f"dM{lag}_possible"] = change
            # Store timing bounds as diagnostics, never pass a retrospective value as an input.
            obs.append(row)
    return obs


def summarize(panel, masks, cuts):
    def dates(key):
        return [v["month"] for v in masks if v[key]]
    samples = []
    for lag in DELAYS:
        block = [s for s in masks if s[f"through_{lag}"]]
        samples.append(dict(max_lag=lag, n=len(block), with_quote=sum(x["fixed_quote"] for x in block),
                            same_selected_report=sum(x["same_selected_report"] for x in block),
                            possible_same_report=sum(bool(x["common_report"]) for x in block),
                            route_vs_total=sum(x["route_vs_total"] for x in block)))
    stats = {}
    for method in ("10th", "30d"):
        stats[method] = {}
        late = {r["month"] for r in cuts if r["method"] == method and
                r["scenario"] == "month_end" and r["target_unreleased"]}
        for group in ("all", "late_only"):
            for cutoff in ASOF:
                data = [r for r in cuts if r["method"] == method and r["scenario"] == cutoff
                        and (group == "all" or r["month"] in late)]
                require(len(data) == len({v["month"] for v in data}) > 0, "Repeated monthly decision")
                keys = ["target_unreleased", "target_has_level", "prev_growth", "prev_level",
                        "current_route", "prev_route", "current_cpi_published", "full_cost_certified"]
                keys += [f"{prefix}{k}_possible" for k in DELAYS for prefix in ("M","dM")]
                stats[method][group+"_"+cutoff] = dict(n=len(data), **{
                    key:sum(bool(row[key]) for row in data) for key in keys})
    main = [r for r in cuts if r["scenario"] == "quote" and r["method"] == "10th"]
    lags = {}
    for key in ("days_since_previous", "days_to_release"):
        a = [r[key] for r in main]
        lags[key] = [min(a), median(a), max(a)]
    return dict(samples=samples, cutoffs=stats, min_median_max=lags,
                route_levels=len(dates("paired")), route_changes=len(dates("route_change")),
                joint_report_levels=dict(Counter(p["report"] for p in panel if p["report"])),
                selected_report_switches=[v["month"] for v in masks if v["route_change"] and not v["same_selected_report"]],
                no_common_report=[v["month"] for v in masks if v["route_change"] and not v["common_report"]],
                cost_levels=sum(p["real_cost"] is not None for p in panel),
                no_cost_level=[p["month"] for p in panel if p["real_cost"] is None],
                national_vs_route=dates("route_vs_total"), utilization_vs_route=dates("route_vs_util"),
                flat_utilization=dates("util_flat"), cost_changes=len(dates("cost_change")),
                sum_gap_months=[r["month"] for r in panel if r["sum_gap_t"]],
                same_day_input_cases=[r["month"] for r in main if not r["M1_possible"]
                                      and panel[PERIOD.index(r["month"])-1]["cost_floor"] == r["day"]])


def split_predictors(cuts, ledger, pairs):
    """Keep dated prior inputs, conditional same-day quotes and future outcomes apart."""
    dated, conditional, targets = [], [], []
    priced = {r["month"]: r for r in pairs if r["method"] == "10th" and r["status"] == "matched"}
    for r in cuts:
        if r["method"] != "10th" or r["scenario"] != "quote":
            continue
        t, day = r["month"], r["day"]
        prev = PERIOD[PERIOD.index(t)-1]
        v, before, p = ledger[t], ledger[prev], priced.pop(t)
        require(day == p["date"] and r["target_unreleased"] and day < v["published_at"][:10],
                "Same-day or earlier outcome")
        require(r["prev_growth"] and r["last_published_month"] == prev and
                available(before["published_at"][:10], day), "Prior release not known")
        require(r["prev_level"] == (before["first_t"] is not None), "Previous disclosure scope")
        dated.append(dict(month=t, day=day, previous=prev, prior_stamp=before["published_at"],
                          prior_mom_pct=before["first_mom_pct"], prior_t=before["first_t"]))
        conditional.append(dict(month=t, day=day, contract=p["contract"], days=p["days"],
                                spot=p["spot"], close=p["close"], settle=p["settle"],
                                log_ratio_close=log(p["close"]/p["spot"]),
                                log_ratio_settle=log(p["settle"]/p["spot"]),
                                same_day_order_verified=False))
        targets.append(dict(month=t, published_at=v["published_at"], first_mom_pct=v["first_mom_pct"],
                            first_t=v["first_t"], source_url=v["source_url"]))
    require(not priced, "Unaccounted primary quotes")
    return dated, conditional, targets


def files():
    return [
        HERE / f"{key}.py" for key in ("contract_audit", "vintage_audit", "phase1_panel", "phase1_book")
    ] + [doc(key) for key in ("intake", "measurement", "gfex_extra")] + [
        audit(key) for key in ("carry", "clock", "cost", "trade_dates")
    ]


def asof_change(cuts):
    """Count additional observable endpoints within a fixed, unreleased target set."""
    base = [r for r in cuts if r["method"] == "10th"]
    groups = {s: mapped([r for r in base if r["scenario"] == s], "month") for s in ASOF}
    changes = []
    for t, later in groups["month_end"].items():
        if not later["target_unreleased"]:
            continue
        early, same = groups["quote"][t], groups["quote_inclusive"][t]
        for metric in ("M1_possible", "dM1_possible"):
            require(early[metric] <= same[metric] <= later[metric], "Non-nested observation clocks")
        changes.append(dict(month=t, day=early["day"], end=later["cutoff"],
                            target_release=later["target_release"], quote=early["dM1_possible"],
                            inclusive=same["dM1_possible"], month_end=later["dM1_possible"],
                            added=later["dM1_possible"] and not early["dM1_possible"]))
    return changes


def build(home, bars):
    q, e, m, u, hist, trades = inputs(home)
    core = background(home, trades)
    vintages, table = vintage_audit.build(home)
    ledger = series(table, PERIOD)
    panel, masks = operating(ledger, q, e, m, u, hist, core)
    exceptions = []
    contracts, pairs = contract_audit.build(home, bars=bars, exceptions=exceptions)
    require(contracts["five_minute"]["checked"] and
            len(exceptions) == contracts["five_minute"]["any_difference"], "Bar replay incomplete")
    for p in pairs:
        if p["method"] == "10th":
            t = p["month"]
            require(p["contract"] == q[t]["contract"] and p["days"] == int(q[t]["days_to_expiry"]),
                    "Main contract or tenor changed")
            close(p["close_basis"], float(q[t]["basis_yuan"]))
            close(log(p["close"]/p["spot"]), float(q[t]["basis_log"]))
    cuts = cutoff_rows(e, hist, pairs)
    dated, conditional, targets = split_predictors(cuts, ledger, pairs)
    changes = asof_change(cuts)
    stats = summarize(panel, masks, cuts)
    stats["added_at_month_end"] = sum(r["added"] for r in changes)
    stats["route_reports"] = sum(map(len, hist.values()))
    stats["total_report_rows"] = len(measurement(home, "开工率版本.csv"))
    stats["core_coverage"] = {
        key:sum(r[key] != "" for r in core.values()) for key in next(iter(core.values()))
    }
    stats["core_coverage"]["original_value_verified"] = sum(
        r["original_value_verified"] == "True" for r in core.values())
    stats["trade_sources"] = dict(Counter(r["trade_source"] for r in core.values()))
    tables = {
        "月度背景.csv": list(core.values()), "联合观察.csv": panel,
        "产量版本.csv": table, "工艺与投入窗口.csv": masks, "合约配对.csv": pairs,
        "信息截止.csv": cuts, "同月截止对照.csv": changes, "已发布前值.csv": dated,
        "待核同日报价.csv": conditional, "首报目标.csv": targets, "日线差异.csv": exceptions,
    }
    tables = {"字段字典.csv": dictionary(tables), **tables}
    info = dict(
        snapshot="2026-12-17", base_commit="390151533199eb68d34da919f3e09b7d6c22469b",
        sha256_lf=fingerprints(files()), model="LC_DSGE_EQCHAIN_20261126",
        background=[CORE[0], CORE[-1]], joint=[PERIOD[0], PERIOD[-1]],
        vintages=vintages, contracts=contracts, panels=stats,
        private_rows={k:len(v) for k,v in tables.items()},
        full_realtime_inputs=False, fitted=False, forecast_evaluated=False,
        scope="Observed release dates only. Same-day quote order unverified. Input counts are upper "
              "bounds conditional on timely undated sources. No historical parameter estimation.",
    )
    return info, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("home", "bars", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    out = private_directory(args.out)
    info, tables = build(args.home, args.bars)
    workbook(out, tables, info)
    finish(out, info, tables)
    print(info["private_rows"])


if __name__ == "__main__":
    main()
