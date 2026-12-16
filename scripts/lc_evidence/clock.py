"""Publication calendar sensitivity and deterministic two-version discrepancies."""

import argparse
import json
from calendar import monthrange
from datetime import date
from math import fsum, log, sqrt
from pathlib import Path

import numpy as np

from . import finite_score as fs
from . import rates, signs
from . import sign_history as sh
from . import sign_maps as rules
from .finite_kernels import load_bank
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    doc,
    fingerprints,
    finish,
    mapped,
    measurement,
    private_directory,
    read,
    require,
    rows,
)

SPEC = HERE / "clock_scope.json"
PLAN = read(SPEC)
FILES = list(
    dict.fromkeys(
        [
            *signs.FILES,
            HERE / "signs.py",
            audit("signs"),
            SPEC,
            Path(__file__).resolve(),
            doc("mofcom"),
            doc("sichuan_acid"),
            doc("measurement"),
            audit("cost"),
            audit("carry"),
            HERE / "rates.py",
            rates.NBS,
            rates.CHAIN,
            rates.PLAN_FILE,
        ]
    )
)
N, T, G = sh.N, sh.T, sh.G
REFERENCE = fs.WINDOW
DISABLED = 10**6
METRICS = rules.METRICS


def ending(m):
    d = date.fromisoformat(m + "-01")
    return date(d.year, d.month, monthrange(d.year, d.month)[1]).isoformat()


def when(day):
    if not day:
        return DISABLED
    t = date.fromisoformat(day[:10])
    start = date.fromisoformat(REFERENCE[0] + "-01")
    return 12 * (t.year - start.year) + t.month - start.month


def lookup(folder, key, file):
    report = read(audit(key))
    require(read(folder / "audit.json") == report, "Unverified inputs")
    return rows(folder / file, report["local_sha256"][file])


def ledger(home, cost, carry):
    inputs = mapped(lookup(cost, "cost", "五项水平.csv"), "month")
    listed = lookup(carry, "carry", "固定日配对.csv")
    pairs = mapped([r for r in listed if r["method"] == "10th"], "date")
    levels = mapped(measurement(home, "联合观察月表.csv"), "month")
    q = mapped(measurement(home, "月报版本核对.csv"), "month")
    nbs = mapped(measurement(home, "统计局月价.csv"), "month")
    cpi = rates.cpi()
    sup = read(doc("measurement"))["supplement_2024_08"]
    require(sorted(inputs) == sorted(q) == sorted(levels) == sorted(nbs) == REFERENCE, "Calendar")
    require(
        sup["date"] == "2024-09-06" and sup["origin_mom_pct"] == -6 and sup["origin_t"] is None,
        "August evidence",
    )
    out = []
    for month in REFERENCE:
        i, v, r, p = inputs[month], levels[month], q[month], nbs[month]
        inp = bool(i["sichuan5"])
        priced = v["basis_date"]
        if priced:
            quote = pairs[priced]
            require(quote["contract"] == v["contract"] and priced[:7] == month, "Basis day")
            close(float(quote["spot"]), float(v["spot_paired"]))
        else:
            quote = {"close": "", "settle": ""}
        require(r["month"] == "2024-08" or (r["date"] and r["origin_change_pct"]), "First announcement")
        growth = sup["date"] if month == "2024-08" else r["date"][:10]
        cpi_date = cpi[month][1]
        require(cpi_date > ending(month) and growth[:7] >= month, "Unexpected release timing")
        require(not inp or (p["release_latest"] and i["published"] and int(p["dekads"]) == 3), "Input date")
        out.append(
            {
                "month": month,
                "end": ending(month),
                "P": cpi_date,
                "Q": growth,
                "Q_strict": growth if growth > ending(month) else "",
                "Q_levels": r["date"][:10] if r["origin_t"] else "",
                "B": priced,
                "M": max(cpi_date, p["release_latest"], i["published"]) if inp else "",
                "acid": i["published"],
                "caustic": p["release_latest"],
                "MOFCOM_timestamp_verified": False,
                "original_t": r["origin_t"],
                "precision": r["nominal_half_step_t"],
                "case_t": r["case_Q"],
                "book_t": r["book_Q"],
                "close": quote["close"],
                "settle": quote["settle"],
                "day_P": v["spot_paired"],
                "monthly_P": v["P"],
                "baseline_cost": i["sichuan5"],
                "tariff": i["alternative5"],
                "friday": i["last_friday5"],
            }
        )
    require([r["month"] for r in out if not r["M"]] == fs.PLAN["unobserved_cost_levels"], "Cost mask")
    require(sum(bool(r["B"]) for r in out) == len(pairs) == 21, "Quote set")
    return out


def design(record, name):
    available = []
    for k in fs.LABELS:
        field = "Q_levels" if name == "dated_levels" and k == "Q" else k
        if name.startswith("dated_postclose") and k == "Q":
            field = "Q_strict"
        for row in fs.DATES[k]:
            js = np.flatnonzero(row)
            end = int(js.max())
            # Published growth is itself a single release. Reconstructed
            # growth instead requires both adjacent level releases.
            required = [end] if k == "Q" and field != "Q_levels" else js
            h = max([end, *[when(record[j][field]) for j in required]])
            if name == "index" or (name == "dated_price_now" and k == "P"):
                h = end
            if (name.endswith("_no_M") and k == "M") or (name == "dated_no_B" and k == "B"):
                h = DISABLED
            available.append(h)
    return np.array(available)


def gap(a, b, ra=0.0, rb=0.0):
    require(a > ra >= 0 and b > rb >= 0, "Reporting interval")
    return max(0.0, log((a - ra) / (b + rb)), log((b - rb) / (a + ra)))


def floor(values):
    require(len(values) > 2 and min(values) >= 0, "At least three months")
    worst = max(values)
    n = len(values)
    squares = fsum(x * x for x in values)
    return {
        "n": n,
        "incompatible_intervals": sum(x > 0 for x in values),
        "min_shared_uniform_log": 0.5 * worst,
        "min_pooled_rms_log": 0.5 * sqrt(squares / n),
        "best_omission_rms_log": 0.5 * sqrt(max(0.0, squares - worst * worst) / (n - 1)),
    }


def disagreements(table):
    definitions = [
        ("original_t", "case_t", "Q"),
        ("original_t", "book_t", "Q"),
        ("book_t", "case_t", "Q"),
        ("close", "settle", "B"),
        ("monthly_P", "day_P", "P"),
        ("baseline_cost", "tariff", "M"),
        ("baseline_cost", "friday", "M"),
    ]
    stats = []
    local = []
    for key, (x, y, k) in zip(PLAN["cases"], definitions, strict=True):
        errors = []
        for r in table:
            if not r[x] or not r[y]:
                continue
            a, b = float(r[x]), float(r[y])
            ra = float(r["precision"]) if x == "original_t" else (0.5 if x == "book_t" else 0.0)
            rb = 0.5 if k == "Q" else 0.0
            u = gap(a, b, ra, rb)
            errors.append(u)
            local.append(
                {
                    "comparison": key,
                    "month": r["month"],
                    "signed_gap": log(a / b),
                    "interval_distance": u,
                    "necessary_uniform_log": 0.5 * u,
                }
            )
        assumed = fs.PLAN["errors"].get(k, fs.LINK[2])
        stats.append(
            {
                "comparison": key,
                "field": k,
                "assumed_sd_for_scale_only": assumed,
                "definition_sensitivity": k != "Q",
                **floor(errors),
            }
        )
    return stats, local


def cap(t, d):
    if d == "cutoff":
        return T - 1
    if d == "after_releases":
        return T + 12
    return t + int(d)


def exercise(table, history, bank):
    reference = signs.verify()
    loaded, info = load_bank(bank)
    require(info == read(audit("recovery"))["bank"], "Bank")
    raw = fs.raw_load(loaded[fs.BASE])
    levels, _ = signs.panel(history, sh.verify())
    ends, signal, actual, model = rules.design("PQBM", raw, levels)
    require(np.array_equal(ends, design(table, "index")), "Time alignment")
    calendar = []
    primary = []
    blocks = {}
    checks = 0.0
    saved = {int(r["lag_cap"]): r for r in reference["primary"] if r["design"] == "PQBM"}
    for variant in PLAN["calendars"]:
        days = design(table, variant)
        require(np.all(days >= ends), "Forward-looking release assignment")
        for lag in PLAN["timing"]:
            miss = np.zeros(2, dtype=int)
            selected = np.empty((T, G, len(METRICS)))
            total = np.zeros((T, len(fs.LABELS)), int)
            for t in range(T):
                cutoff = cap(t, lag)
                keep = days <= cutoff
                prob, _, _, ties, _ = rules.evaluate(
                    signal[keep, t * N : (t + 1) * N], actual[keep, fs.SHOCKS :], model[keep], t
                )
                total[t] = [keep[fs.SLICES[c]].sum() for c in fs.LABELS]
                miss += ties
                selected[t] = prob
                calendar.append(
                    {
                        "variant": variant,
                        "horizon": lag,
                        "target": REFERENCE[t],
                        "count": int(keep.sum()),
                        **dict(zip(fs.LABELS, total[t].tolist(), strict=True)),
                        "tie_omega": ties[0],
                        "tie_m": ties[1],
                        **dict(zip(METRICS, prob.mean(axis=0), strict=True)),
                    }
                )
            blocks[variant, lag] = selected
            summary = rules.stats(selected)
            if variant == "index":
                compare = saved[lag if isinstance(lag, int) else 34]
                checks = max(checks, max(abs(summary[q] - compare[q]) for q in METRICS))
            else:
                require(
                    (selected[:, :, 3:] - blocks["index", lag][:, :, 3:]).max() < 2e-12,
                    "Removing observations cannot increase oracle information",
                )
            primary.append(
                {
                    "variant": variant,
                    "horizon": lag,
                    "no_signal_demand": int(miss[0]),
                    "no_signal_cost": int(miss[1]),
                    **{"last_" + c: x for c, x in zip(fs.LABELS, total[-1].tolist(), strict=True)},
                    **summary,
                }
            )
    require(checks < 1e-12, "Baseline")
    diff = [
        {"variant": v, "horizon": h, **rules.stats(blocks[v, h] - blocks["index", h])}
        for v in PLAN["calendars"]
        if v != "index"
        for h in PLAN["timing"]
    ]
    return calendar, primary, diff, float(checks)


def compute(home, cost, carry, history, bank, out):
    target = private_directory(out)
    v = ledger(home, cost, carry)
    gaps, local = disagreements(v)
    calendar, summary, deltas, checks = exercise(v, history, bank)
    rec = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "early_or_same_day_growth": [r["month"] for r in v if r["Q"] <= r["end"]],
        "first_levels": sum(bool(r["Q_levels"]) for r in v),
        "growth_months": sum(bool(r["Q"]) for r in v),
        "missing_first_level_only_growth": sum(bool(r["Q"]) and not r["Q_levels"] for r in v),
        "input_levels": sum(bool(r["M"]) for r in v),
        "primary": summary,
        "baseline_check": checks,
        "versions": gaps,
        "reference_policy": sh.PLAN["policy"],
        "paths": sh.N * T,
        "actual_forecast": False,
        "complete_real_time_archive": False,
        "uncertainty_fitted": False,
        "scope_note": "Dated cases model an information restriction on synthetic observations. A source release date is not a simultaneous complete vintage. Include the dated growth masks as optimistic, cost withheld cases as sensitivity. No actual history or direction inferred.",
    }
    return finish(
        target,
        rec,
        {
            "月度信息及口径.csv": v,
            "口径逐月误差界.csv": local,
            "日期与方向判断.csv": calendar,
            "发布窗口.csv": summary,
            "相对月序.csv": deltas,
        },
    )


def verify():
    r = read(audit("clock"))
    check_hashes(r, FILES)
    require(r["baseline_check"] < 1e-12 and r["scope"] == PLAN and r["paths"] == 3360, "Check signals")
    require(
        r["first_levels"] == 21
        and r["growth_months"] == 35
        and r["input_levels"] == 31
        and r["early_or_same_day_growth"] == ["2024-12", "2025-01"],
        "Dates",
    )
    data = {(z["variant"], z["horizon"]): z for z in r["primary"]}
    require(len(data) == len(PLAN["timing"]) * len(PLAN["calendars"]), "Coverage")
    for k in METRICS:
        close(data["index", "after_releases"][k], data["dated_growth", "after_releases"][k], 1e-12)
    require(
        data["dated_growth", "after_releases"]["last_Q"] == 34
        and data["dated_levels", "after_releases"]["last_Q"] == 20
        and data["dated_postclose", "after_releases"]["last_Q"] == 32,
        "Direct and reconstructed release counts",
    )
    require(
        len(r["versions"]) == 7
        and all(z["best_omission_rms_log"] <= z["min_pooled_rms_log"] + 1e-13 for z in r["versions"]),
        "Bounds",
    )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    keys = ("home", "cost", "carry", "history", "bank", "out")
    for k in keys:
        cli.add_argument("--" + k, type=Path)
    a = cli.parse_args()
    paths = [getattr(a, k) for k in keys]
    require(all(paths) or not any(paths), "Incomplete paths")
    r = compute(*paths) if all(paths) else verify()
    print(
        json.dumps(
            {v["variant"]: [v["no_signal_cost"], v["joint"]] for v in r["primary"] if v["horizon"] == 0}
        )
    )
