"""Additional E25 checks for work in progress, delivery timing and inventory locations."""

import argparse
from calendar import monthrange
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import feed_window_sources as sources, material_test as previous
from .feed_window_solve import Ledger, TOL, free_addition, min_spread, solve
from .record import HERE, VERIFY, check_hashes, close, digest, fingerprints, finish
from .record import intake, mapped, private_directory, read, require, rows

PLAN = sources.PLAN
PRIOR = VERIFY / "lc_evidence_structure_20261219.json"
REPORT = VERIFY / "lc_evidence_feed_window_20261219.json"
FILES = list(dict.fromkeys([*previous.FILES, *sources.FILES, PRIOR,
                            HERE / "feed_window_solve.py", Path(__file__).resolve()]))


def _days(month):
    return monthrange(*map(int, month.split("-")))[1]


def _design(home, ledger, arrays):
    """Compute five product loads separately from upstream materials balances."""
    n = len(ledger) - 1
    products = previous.feed.products(home, previous.feed.mat.ledger(home))[:n]
    rate = previous.feed.usage.ranges(previous.feed.usage.firm_rows()[0])
    recipe = PLAN["alternative_lfp"]
    close(recipe["internal_t"] + recipe["remaining_t"], recipe["production_t"])
    alt = recipe["internal_t"] / recipe["approx_lfp_t"]
    supply = mapped(intake(home, "monthly_context.csv"), "month")
    survey = mapped(intake(home, "lc_inventory.csv"), "date")
    panel, rates = [], {}
    for intensity in PLAN["intensities"]:
        original = intensity.split("_")[-1]
        j = ["low", "high"].index(original)
        values = []
        for t, (point, obs) in enumerate(zip(ledger[1:], products)):
            date = point["month"]
            require(obs["month"] == date, "Observation date mismatch")
            inputs = np.array([obs["lfp"], obs["lmo"], obs["lco"], obs["ncm333"] + obs["ncm523"]])
            factors = np.array([rate[k][j] for k in ("LFP", "LMO", "LCO", "ordinary")])
            close(inputs @ factors, arrays[original]["ordinary"][t])
            if intensity.startswith("lopal") and recipe["period"][0] <= date <= recipe["period"][1]:
                factors[0] = alt
            pieces = inputs * factors
            values.append(pieces)
            panel.append(dict(month=date, intensity=intensity, days=_days(date),
                              lfp_intensity=factors[0], lfp_t=pieces[0], lmo_t=pieces[1],
                              lco_t=pieces[2], ncm333_523_t=pieces[3], total_t=pieces.sum()))
        rates[intensity] = np.array(values)
    trade, stock = {}, {}
    for key, shift in zip(PLAN["trade"], (0, 1)):
        trade[key] = np.array([float(supply[ledger[t-shift]["month"]]["M_t"]) -
                               float(supply[ledger[t]["month"]]["X_t"]) for t in range(1, n+1)])
    for t, entry in enumerate(ledger[1:]):
        close(trade["same_month"][t], entry["net"])
    for key in PLAN["surveys"]:
        rec = [survey[r[key]] for r in ledger]
        stocks = np.array([[float(x[k + "_t"]) for k in ("smelter", "downstream", "other")]
                           for x in rec])
        total = np.array([float(x["stock_t"]) for x in rec])
        for r, i, j in zip(rec, total, stocks.sum(axis=1)):
            close(i - j, float(r["total_minus_three"]))
            require(abs(i - j) <= PLAN["max_rounding_t"], "Survey aggregation")
        zero = np.zeros(n+1)
        empty = np.zeros((n+1, 0))
        stock[key] = {"total": (zero, total[:, None]), "smelter": (zero, stocks[:, :1]),
                      "sectors": (zero, stocks), "all": (total, empty), "zero": (zero, empty)}
    return rates, trade, stock, panel


def limits(pieces, days):
    load = pieces.sum(axis=1)
    for name, terms in PLAN["calendars"].items():
        proportions = np.column_stack([np.ones(len(days)) if a == "month" else np.minimum(1., a / days)
                                       for a in terms])
        yield name, (proportions * pieces).sum(axis=1), np.zeros(len(load))
    yield "one", load, np.zeros(len(load))
    yield "two", load, load


def elapsed(m, days, prior_days, uniform):
    """Minimum integer day limit, still allowing at most two calendar boundaries."""
    lo, hi = 0, int(max(days + prior_days))
    while lo < hi:
        mid = (lo + hi) // 2
        if uniform:
            first = np.minimum(1., mid / days)
            second = np.minimum(1., np.maximum(0., (mid - prior_days) / days))
        else:
            first = np.full_like(days, int(mid > 0))
            second = (mid > prior_days).astype(float)
        ans = solve(m, m.load * first, m.load * second)
        if ans["value"] <= TOL:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _phase31(base):
    path = base / "结构检验与参数恢复/实物与识别/audit.json"
    require(digest(path) in read(PRIOR)["index"], "Previous local verification digest")
    name = "material_bounds.csv"
    old = rows(path.parent / name, read(path)["local_sha256"][name])
    keys = ["production", "survey", "stock", "intensity", "timing"]
    relevant = [r for r in old if r["basket"] == "ordinary" and int(r["timing"]) > 0]
    output = {tuple(r[k] for k in keys) + (float(r["survival"]),): r for r in relevant}
    require(len(output) == len(relevant) == 64, "Earlier one and two month checks")
    return output


def _paths(serial, label, m, point, ledger, survey):
    work = point["schedule"]
    entry = work[1:].sum(axis=1)
    inventory = point["stock"]
    wip = float(work[0].sum())
    for i, r in enumerate(ledger[1:]):
        next_wip = wip + entry[i] - m.load[i]
        close(next_wip, work[:i+2, i+1:].sum(), 1e-6)
        yield dict(pair=serial, setting=label, month=r["month"], prior_survey=ledger[i][survey],
                   survey=r[survey], q_t=m.output[i], profile_net_t=m.net[i],
                   extra_t=(point["additions"][i] if "additions" in point else
                            m.net[i] * point.get("used_lambda", 0.)),
                   begin_stock_t=inventory[i], end_stock_t=inventory[i+1],
                   lost_t=(1 - m.survival) * inventory[i], load_t=m.load[i],
                   advance_two_t=work[i-1, i] if i else 0.,
                   advance_one_t=work[i, i], current_t=work[i+1, i],
                   feed_t=entry[i], wip_start_t=wip, wip_end_t=next_wip,
                   slack_t=point["available"][i] - entry[i])
        wip = next_wip


def _span(months, indices):
    return "" if indices is None else "..".join(months[i] for i in indices)


def paired(ledger, rates, trade, stock, prior):
    records, paths, timing, comparisons = [], [], [], []
    months = [p["month"] for p in ledger[1:]]
    days = np.array([_days(x) for x in months])
    prior_days = np.array([_days(p["month"]) for p in ledger[:-1]])
    names = ["production", "survey", "stock", "survival", "intensity"]
    scenarios = product(PLAN["production"], PLAN["surveys"], PLAN["inventory"],
                        PLAN["survival"], PLAN["intensities"])
    for idx, key in enumerate(scenarios, 1):
        prod, survey, rule, alpha, intensity = key
        info = dict(pair=idx, **dict(zip(names, key)))
        q = np.array([p[prod] for p in ledger[1:]])
        pieces = rates[intensity]
        load = pieces.sum(axis=1)
        calendar = list(limits(pieces, days))
        base = dict(**info, two_month_feasible=False, opening_t=None, opening_first_ratio=None,
                    opening_first_equiv_days=None, second_fraction=None, earliest_days=None,
                    uniform_days=None, second_support="", error=None)
        for trade_name, net in trade.items():
            m = Ledger(q, load, net, *stock[survey][rule], alpha)
            for method, one, two in calendar:
                first = trade_name == "same_month"
                fit = solve(m, one, two, diagnose=first)
                value = fit["value"]
                row = dict(**info, timing=method, trade=trade_name, net_multiplier=value,
                           closed=value <= TOL, supplied=value <= 1. + TOL,
                           survey_shares=json.dumps(fit["weights"].tolist()),
                           opening_capacity_t=one[0] + two[1], error=fit["error"],
                           first_closed_failure=months[fit["first_bad"]] if "first_bad" in fit else "",
                           first_single_interval=_span(months, fit.get("first_interval")),
                           worst_interval=_span(months, fit.get("worst_interval")),
                           deficit_t=fit.get("deficit"), support="|".join(
                               _span(months, pair) for pair in fit.get("support", [])))
                records.append(row)
                fit["used_lambda"] = value
                paths.extend(_paths(idx, method + "_" + trade_name, m, fit, ledger, survey))
                if not first:
                    continue
                if method in PLAN["cushions"] and rule in ("total", "smelter") and intensity in ("low", "high"):
                    rank = "1" if method == "one" else "2"
                    legacy = "stock" if rule == "total" else "smelter"
                    ref = prior[prod, survey, legacy, intensity, rank, alpha]
                    old = float(ref["net_multiplier"])
                    close(value, old, TOL)
                    require(row["closed"] == (ref["closed"] == "constant"), "Earlier E25 status")
                    comparisons.append(dict(pair=idx, timing=method, previous_pair=ref["pair"],
                                            previous=old, current=value, gap=abs(value - old)))
                if method != "two" or not row["closed"]:
                    continue
                opening = solve(m, one, two, "opening")
                second = solve(m, one, two, "second")
                w0 = opening["value"] * sum(load[:2])
                close(w0, opening["schedule"][0].sum(), TOL * max(load))
                paths.extend(_paths(idx, "min_opening", m, opening, ledger, survey))
                paths.extend(_paths(idx, "min_second", m, second, ledger, survey))
                base.update(two_month_feasible=True, opening_t=w0, opening_first_ratio=w0 / load[0],
                            opening_first_equiv_days=w0 * days[0] / load[0],
                            second_fraction=second["value"], earliest_days=elapsed(m, days, prior_days, False),
                            uniform_days=elapsed(m, days, prior_days, True),
                            second_support="|".join(_span(months, p) for p in second["support"]),
                            error=max(opening["error"], second["error"]))
                require(base["earliest_days"] <= base["uniform_days"], "Timing order")
        timing.append(base)
    require(len(comparisons) == len(prior), "Complete prior crosswalk")
    return records, paths, timing, comparisons

def flexible(ledger, rates, trade, stock, static):
    """No assumed sourcing profile, including unrestricted changes in location shares."""
    records, paths = [], []
    months = [p["month"] for p in ledger[1:]]
    days = np.array([_days(x) for x in months])
    named = ["production", "survey", "stock", "survival", "intensity"]
    by_key = {tuple(r[k] for k in named) + (r["timing"],): r for r in static if r["trade"] == "same_month"}
    rules = PLAN["inventory"] + ["vary_total", "vary_smelter"]
    scenarios = product(PLAN["production"], PLAN["surveys"], rules,
                        PLAN["survival"], PLAN["intensities"])
    for idx, key in enumerate(scenarios, 1):
        prod, survey, rule, alpha, intensity = key
        q = np.array([p[prod] for p in ledger[1:]])
        pieces = rates[intensity]
        fixed, cols = stock[survey][rule.removeprefix("vary_")]
        if rule.startswith("vary_"):
            cols = np.diag(cols[:, 0])
        ledger_case = Ledger(q, pieces.sum(axis=1), trade["same_month"], fixed, cols, alpha)
        for method, one, _ in limits(pieces, days):
            if method not in ("typical", "one"):
                continue
            ans = free_addition(ledger_case, one)
            share = ans["value"] / float(sum(ledger_case.load))
            no_extra = share < TOL
            if key + (method,) in by_key:
                ref = by_key[key + (method,)]
                require(no_extra == ref["closed"], "Same closure for both minima")
                require(ans["value"] <= ref["net_multiplier"] * sum(ledger_case.net)
                        + TOL * sum(ledger_case.load), "Net profile must cost weakly more")
            spread = None
            err = ans["error"]
            if no_extra and rule.startswith("vary_"):
                best = min_spread(ledger_case, one)
                spread = best["value"]
                err = max(err, best["error"])
                paths.extend(_paths(idx, "spread_" + method, ledger_case, best, ledger, survey))
            label = "free_" + method
            records.append(dict(pair=idx, **dict(zip(named, key)), timing=method,
                                closed=no_extra, extra_t=ans["value"], share=share,
                                weights=json.dumps(ans["weights"].tolist()), error=err, spread=spread,
                                support="|".join(_span(months, p) for p in ans["support"])))
            paths.extend(_paths(idx, label, ledger_case, ans, ledger, survey))
    return records, paths

def _group(table, **same):
    return [r for r in table if all(r[k] == v for k, v in same.items())]


def _single(table, **same):
    found = _group(table, **same)
    require(len(found) == 1, "Expected unique scenario")
    return found[0]


def _reference(records, dates, extra, intensity):
    rule = dict(production="book", survey="previous", survival=.99, intensity=intensity)
    assumption = dict(**rule, stock="total")
    item = _single(dates, **assumption)
    thresholds = {}
    for method in [*PLAN["calendars"], *PLAN["cushions"]]:
        same = _single(records, **assumption, timing=method, trade="same_month")
        delay = _single(records, **assumption, timing=method, trade="delay_import")
        thresholds[method] = dict(same=same["net_multiplier"], delay=delay["net_multiplier"],
                                  first=same["first_closed_failure"],
                                  interval=same["first_single_interval"], worst=same["worst_interval"])
        if method in ("typical", "one"):
            fixed = _single(extra, **assumption, timing=method)
            variable = _single(extra, **rule, stock="vary_total", timing=method)
            smelter = _single(extra, **rule, stock="vary_smelter", timing=method)
            thresholds[method].update(extra_t=fixed["extra_t"], extra_share=fixed["share"],
                                      vary_total_spread=variable["spread"],
                                      vary_smelter_spread=smelter["spread"],
                                      vary_smelter_extra_t=smelter["extra_t"])
    return dict(**{k: item[k] for k in ("two_month_feasible", "opening_first_ratio",
                                      "second_fraction", "second_support", "earliest_days",
                                      "uniform_days")}, profiles=thresholds)


def summary(records, dates, extra, old):
    # Only whole-window results and interval labels. No daily series or
    # dated levels of monthly output, inventory, receipts, use or prices.
    report = {}
    for name, intensity in [("prior", ("low", "high")), ("alternative", ("lopal_low", "lopal_high"))]:
        scenarios = [r for r in records if r["intensity"] in intensity]
        e = [r for r in extra if r["intensity"] in intensity]
        sectors = {}
        for mode in ("typical", "one", "two"):
            cases = _group(scenarios, timing=mode, trade="same_month")
            delayed = _group(scenarios, timing=mode, trade="delay_import")
            sectors[mode] = {}
            for location in PLAN["inventory"]:
                v = _group(cases, stock=location)
                ratios = [r["net_multiplier"] for r in v]
                sectors[mode][location] = dict(
                    cases=len(v), closed=sum(r["closed"] for r in v),
                    with_net=sum(r["supplied"] for r in v),
                    with_net_delayed=sum(r["supplied"] for r in _group(delayed, stock=location)),
                    ratio_range=[min(ratios), max(ratios)],
                )
        report[name] = dict(
            coverage=sectors,
            varying={k: sum(t["closed"] for t in _group(e, stock=k, timing="typical"))
                     for k in ("vary_total", "vary_smelter")},
        )
    errors = [r["error"] for r in records + dates + extra if r["error"] is not None]
    return dict(
        reference={level: _reference(records, dates, extra, level) for level in PLAN["intensities"]},
        groups=report, profiles=len(records), closure_settings=len(dates), extra_checks=len(extra),
        two_month_feasible=sum(r["two_month_feasible"] for r in dates),
        max_normalized_error=max(errors),
        previous_checks=len(old), max_previous_gap=max(r["gap"] for r in old),
    )


def _comparisons(extra, prior):
    gaps = []
    for row in extra:
        if (row["stock"].startswith("vary_") and row["timing"] == "one"
                and row["intensity"] in ("low", "high")):
            name = "stock" if row["stock"] == "vary_total" else "smelter"
            key = row["production"], row["survey"], name, row["intensity"], "1", row["survival"]
            ref = prior[key]["closed_range"]
            require(bool(ref) == row["closed"], "Flexible stock status in previous scope")
            if ref:
                gaps.append(abs(float(ref) - row["spread"]))
    require(gaps and max(gaps) < TOL, "Flexible share replay")
    return dict(feasible=len(gaps), worst_gap=max(gaps))


def run(base, originals):
    start = fingerprints(FILES)
    sources_checked = sources.check_sources(originals)
    home = Path(base) / "第一阶段_产业依据与方程检验/研究复核"
    warehouse, matches = sources.warehouse(home)
    ledger, previous_loads = previous.inputs(Path(base))
    require(ledger[1]["month"] == PLAN["start"] and ledger[-1]["month"] == PLAN["end"],
            "Common period")
    rates, trade, stock, panel = _design(home, ledger, previous_loads)
    prior = _phase31(Path(base))
    records, paths, timing, old = paired(ledger, rates, trade, stock, prior)
    extras, additions = flexible(ledger, rates, trade, stock, records)
    closed = _comparisons(extras, prior)
    tables = {"source_pages.csv": sources_checked, "warehouse_check.csv": matches,
              "input_requirements.csv": panel, "scenarios.csv": records,
              "inventory_schedule.csv": paths, "work_in_progress.csv": timing,
              "unrestricted_supply.csv": extras, "unrestricted_schedule.csv": additions,
              "prior_replay.csv": old}
    require(fingerprints(FILES) == start, "Source changed during calculation")
    metadata = PLAN["alternative_lfp"]
    result = dict(sha256_lf=start, scope=PLAN, months=len(ledger)-1, files=len(sources.CATALOG["sources"]),
                  blocked_or_unusable=len(sources.CATALOG["attempts_not_used"]),
                  conditional_lfp_ratio=metadata["internal_t"] / metadata["approx_lfp_t"],
                  previous_spread=closed, warehouse=warehouse,
                  calculations=summary(records, timing, extras, old),
                  observed_total_consumption=False, structural_estimate=False,
                  prior_data_modified=False, rows={k: len(seq) for k, seq in tables.items()})
    return result, tables


def verify(record):
    check_hashes(record, FILES)
    require(record["scope"] == PLAN and record["months"] == 26, "Scope mismatch")
    require(record["files"] == len(sources.CATALOG["sources"]) and not record["structural_estimate"]
            and not record["prior_data_modified"] and not record["observed_total_consumption"],
            "Research boundary")
    x, w = record["calculations"], record["warehouse"]
    require(x["max_normalized_error"] < TOL and x["max_previous_gap"] < TOL
            and x["profiles"] == 1600 and x["previous_checks"] == 64
            and x["closure_settings"] == 160 and x["extra_checks"] == 448, "Grid")
    require(w["details"] + w["no_details"] == w["aligned"]
            and len(w["incompatible"]) <= w["details"], "Receipt coverage")
    require(set(record["rows"]) == set(record["local_sha256"]), "Missing private fingerprints")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, help="Private research folder")
    cli.add_argument("--originals", type=Path, help="Private PDF and HTML originals")
    cli.add_argument("--out", type=Path, help="New private results directory")
    args = cli.parse_args()
    if not any(vars(args).values()):
        verify(read(REPORT))
        print("Verified code, source manifest and saved aggregate only.")
    else:
        require(all(vars(args).values()), "Supply --base, --originals and --out")
        destination = private_directory(args.out)
        review, tables = run(args.base, args.originals)
        finish(destination, review, tables)
        verify(review)
        print("Full E25 check completed", review["rows"])
