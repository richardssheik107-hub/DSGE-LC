"""Use adjacent *observed* basket levels and their exact dates, leaving all missing months blank."""

import argparse
import json
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import pandas as pd
from release_clock import ROOT, calendar, combine, ensure, first_pair, load, read_csv
from release_signal import (
    CFG,
    HERE,
    H,
    J,
    K,
    build_schedules,
    filters,
    generate,
    inputs,
    risk,
    selectors,
)
from spring_calendar import digest, schedule
from spring_signal import (
    LINK,
    PUBLIC,
    linked_matrix,
    paired,
    published,
    reference_scores,
    schedules_for,
    update_covariance,
)
from spring_signal import inspect as inspect_holiday

DESIGN = HERE / "endpoint_design.json"
CONFIG = json.loads(DESIGN.read_text(encoding="utf8"))
TOL = CONFIG["tolerance"]
MC = CONFIG["mc"]
TABLES = ["dates", "scores", "mixing", "paired_mc"]


def path(k):
    return PUBLIC / ("lc_phase1_endpoint_" + k + "_20261216." + ("json" if k == "audit" else "csv"))


def endpoints(cal, complete):
    """Index at the close of each interval. Preserve its two endpoints and length."""
    keep = [j for j, r in enumerate(cal) if r["complete"]]
    dates = []
    t = np.zeros((len(cal) - 1, len(cal) - 1))
    for i, j in pairwise(keep):
        a, b = cal[i], cal[j]
        t[j - 1, i:j] = 1.0
        raw = max(a["complete"], b["complete"])
        real = max(raw, a["cpi"], b["cpi"])
        same, ref = first_pair(complete["weekly"], [a["month"], b["month"]], "national")
        ensure(raw > b["end"] and real >= raw, "Future price at close")
        dates.append(
            {
                "start": a["month"],
                "end": b["month"],
                "months": j - i,
                "m_release": real.isoformat(),
                "relative_release": raw.isoformat(),
                "same_table_QU": ref or "",
                "joint_date": combine(same, real).isoformat() if same else "",
            }
        )
    return t, dates


def design():
    data = load()
    base = calendar(data)
    t, dates = endpoints(base, data)
    ensure(len(dates) == 31 and sum(r["months"] == 1 for r in dates) == 28, "Endpoint count")
    ensure(np.linalg.matrix_rank(t) == 31 and np.all(t.sum(axis=0) == 1), "Intervals overlap or skip months")
    # D maps levels to monthly changes. Each nonzero row of tD has just -1 and +1.
    diff = np.diff(np.eye(H + 1), axis=0)
    edges = t @ diff
    ensure(
        np.array_equal(
            np.flatnonzero(np.any(edges, axis=0)), [j for j, r in enumerate(base) if r["complete"]]
        ),
        "Unobserved endpoint used",
    )
    ensure(np.all(np.sum(abs(edges), axis=1) == 2 * (t.sum(axis=1) > 0)), "Noise does not telescope")
    ensure(np.array_equal(t, np.tril(t)), "Uses a future value")
    # Identity on spot, released quantities, rounded rates and the target vector.
    op = np.eye(J + H * K)
    for j in [1, 2]:
        op[j * H : (j + 1) * H, j * H : (j + 1) * H] = t
    return op, dates


def masks(keys, lag):
    """Change availability of M and R alone. Q signals retain existing one-month definitions."""
    record = load()
    plans = {name: (q, m) for name, q, m in CFG["plans"]}
    idx = {}
    for hold in (0, 7):
        rows = calendar(record, hold)
        last = None
        for row in rows:
            if row["complete"] is not None:
                if last:
                    raw = max(last["complete"], row["complete"])
                    row["relative_PM"] = raw
                    row["M"] = max(raw, last["cpi"], row["cpi"])
                last = row
        idx[hold] = rows
    return {
        k: [
            tuple(j for j in selectors(idx[k[0]], t, k[1], *plans[k[2]]) if not (lag and j in (H, 2 * H)))
            for t in range(1, H + 1)
        ]
        for k in keys
    }


def fit(plans, info, g, op):
    expanded = op @ g @ op.T
    middle, cells = filters(plans, info, expanded, expanded)
    ensure(not any(c["zero_columns"] for c in cells), "Zero-filled gap used as data")
    result = {}
    for key, v in middle.items():
        w = op[:J, :J].T @ v
        ensure(np.max(abs(risk(g, w) - risk(expanded, v))) < TOL, "Mapped risk differs")
        ensure(np.all(w[np.arange(J)[:, None] % H > np.arange(H * K)[None, :] // K] == 0), "Look-ahead")
        result[key] = w
    return result


def compare(g, w, v):
    # Orthogonal projection identity for nested information. Also applies when
    # the intermediate signal is a *linear combination* of the larger experiment.
    scale = g.diagonal()[J:].reshape(H, K).sum(axis=0)
    delta = v - w
    gain = risk(g, v) - risk(g, w)
    check = ((g[:J, :J] @ delta) * delta).sum(axis=0).reshape(H, K).sum(axis=0) / scale
    ensure(np.max(abs(gain - check)) < TOL and min(gain) > -TOL, "Projection identity")


def estimates(g, op, schemes):
    plain, bridged, plus, info = schemes
    a, _ = filters(plain, info, g, g)
    b = fit(bridged, info, g, op)
    c, _ = filters(plus, info, g, g)
    for k in a:
        compare(g, a[k], b[k])
        compare(g, b[k], c[k])
    return a, b, c


def dated(g, op, external):
    old, info = build_schedules(load())
    plus, _ = build_schedules(schedule())
    old = {k: v for k, v in old.items() if k[2] != "legacy"}
    middle = masks(old, 0)
    a, b, c = estimates(g, op, (old, middle, {k: plus[k] for k in old}, info))
    result = []
    for r in external:
        k = (r["hold"], r["cutoff"], r["plan"])
        j = CFG["targets"].index(r["target"])
        first, mid, last = [risk(g, val[k])[j] for val in (a, b, c)]
        ensure(max(abs(first - r["direct"]), abs(last - r["supplement"])) < TOL, "Comparator")
        result.append(
            dict(
                **{name: r[name] for name in ["hold", "plan", "cutoff", "target"]},
                direct=first,
                endpoint=mid,
                supplement=last,
                endpoint_gain=mid - first,
                remaining_gap=last - mid,
            )
        )
    return result


def linked(matrix, digits, g0, cross, op):
    prior = {
        (r["form"], int(r["lag"]), float(r["gamma"]), r["cutoff"], r["target"]): r
        for r in read_csv(published("mixing"))
    }
    summary = []
    trials = []
    for lag in LINK["lags"]:
        old, info = schedules_for(lag, load())
        plus, _ = schedules_for(lag, schedule())
        mid = masks(old, lag)
        schemes = (old, mid, plus, info)
        initial = linked_matrix(matrix, "additive", "same_quote", lag, LINK["reference_error_sd"], 0.0)
        fixed = estimates(update_covariance(initial, g0, cross), op, schemes)
        for form, weight in product(LINK["forms"], LINK["grid"]):
            z = linked_matrix(matrix, form, "same_quote", lag, LINK["reference_error_sd"], weight)
            g = update_covariance(z, g0, cross)
            informed = estimates(g, op, schemes)
            for k in old:
                _, cutoff, name = k
                if name == LINK["reference_plan"]:
                    continue
                pq = risk(g, informed[0][0, cutoff, LINK["reference_plan"]])
                label = {"form": form, "lag": lag, "gamma": weight, "plan": name, "cutoff": cutoff}
                x, y, u = [risk(g, w[k]) for w in informed]
                fx, fy, fu = [risk(g, w[k]) for w in fixed]
                ensure(min(y - fy) > -TOL, "Uninformed rule exceeds optimum")
                for j, tgt in enumerate(CFG["targets"]):
                    archive = prior[form, lag, weight, cutoff, tgt]
                    vals = [pq[j], x[j], u[j], fx[j], fu[j]]
                    keys = [
                        "without_M",
                        "direct_informed",
                        "supplement_informed",
                        "direct_fixed",
                        "supplement_fixed",
                    ]
                    ensure(
                        max(abs(vals[i] - float(archive[v])) for i, v in enumerate(keys)) < TOL,
                        "Earlier grid",
                    )
                    summary.append(
                        dict(
                            **label,
                            target=tgt,
                            without_M=pq[j],
                            direct_informed=x[j],
                            endpoint_informed=y[j],
                            supplement_informed=u[j],
                            direct_fixed=fx[j],
                            endpoint_fixed=fy[j],
                            supplement_fixed=fu[j],
                        )
                    )
                if (form, lag, cutoff, name) == (
                    MC["form"],
                    MC["lag"],
                    MC["cutoff"],
                    MC["plan"],
                ) and weight in MC["gamma"]:
                    samples = generate(MC["seed"], MC["n"], z, digits)
                    for rule, policies in [("informed", informed), ("fixed", fixed)]:
                        for i, contrast in enumerate(("endpoint_minus_direct", "supplement_minus_endpoint")):
                            wa, wb = policies[i][k], policies[i + 1][k]
                            trials.extend(
                                paired(
                                    samples,
                                    wa,
                                    wb,
                                    risk(g, wb) - risk(g, wa),
                                    dict(**label, rule=rule, contrast=contrast),
                                )
                            )
                    del samples
    ensure(len(summary) == 320 and len(trials) == 48, "Link coverage")
    return summary, trials


def matched_levels(home, dates):
    """No interpolated prices. Keep licensed endpoint values in an optional local CSV."""
    from verify_release import validate

    validate(home)
    table = pd.read_csv(home / "经营成本核对" / "联合观察月表.csv").set_index("month")
    levels = table.dropna(subset=["basket"])
    ensure(len(levels) == 32, "Strict inputs")
    output = []
    for (before, after), row in zip(pairwise(levels.index), dates, strict=True):
        ensure(before == row["start"] and after == row["end"], "Calendar vs data mismatch")
        a, b = levels.loc[before], levels.loc[after]
        p = np.log(b.P / b.cpi) - np.log(a.P / a.cpi)
        m = np.log(b.basket / b.cpi) - np.log(a.basket / a.cpi)
        relative = np.log(b.P / b.basket) - np.log(a.P / a.basket)
        ensure(abs(p - m - relative) < 1.0e-12, "CPI cancellation")
        if row["months"] == 1:
            ensure(abs(b.dlog_basket - m) < 1.0e-11, "Adjacent prices differ")
        else:
            ensure(
                pd.isna(b.dlog_basket) and table.loc[before:after].basket.isna().sum() == 1, "Inferred gap"
            )
        output.append(dict(**row, delta_log_M=m, delta_log_P=p, delta_log_relative=relative))
    x = pd.DataFrame(output)
    total = np.log((levels.basket / levels.cpi).iloc[-1] / (levels.basket / levels.cpi).iloc[0])
    ensure(abs(x.delta_log_M.sum() - total) < 1.0e-12, "Telescoping endpoint sum")
    return x


def digest_map():
    files = [
        DESIGN,
        Path(__file__),
        HERE / "spring_signal.py",
        HERE / "spring_signal_design.json",
        PUBLIC / "lc_phase1_spring_signal_20261216.json",
        published("scores"),
        published("mixing"),
    ]
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in files}


def run(out, synthetic, home=None):
    ensure(not out.exists(), "Output exists")
    inspect_holiday()
    matrix, _, _, hashes = inputs(synthetic)
    op, dates = design()
    raw = matched_levels(home, dates) if home else None
    digits = np.array([r["rate_decimals"] for r in calendar(load())[1:]], dtype=float)
    g, cross, reference, _ = reference_scores(matrix, digits)
    scores = dated(g, op, reference)
    summary, trials = linked(matrix, digits, g, cross, op)
    ensure(len(scores) == 260 and max(r["abs_z"] for r in trials) < MC["max_abs_z"], "Diagnostics")
    audit = {
        "sha256_lf": digest_map(),
        "synthetic_inputs": hashes,
        "adjacent": 28,
        "two_month_contrasts": 3,
        "check_dates": len(dates),
        "strict_levels": 32,
        "total_target_months": H,
        "cumulative_and_same_report_QU": sum(r["months"] == 2 and bool(r["joint_date"]) for r in dates),
        "dated": len(scores),
        "linked": len(summary),
        "mc_rows": len(trials),
        "seed": MC["seed"],
        "n": MC["n"],
        "largest_mc_z": float(max(r["abs_z"] for r in trials)),
        "inserted_monthly_values": 0,
        "first_order_only": True,
        "industry_estimation": False,
    }
    out.mkdir(parents=True, exist_ok=False)
    for key, values in zip(TABLES, (dates, scores, summary, trials), strict=True):
        file = out / path(key).name
        pd.DataFrame(values).to_csv(
            file, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.15g"
        )
        audit["sha256_lf"][path(key).relative_to(ROOT).as_posix()] = digest(file)
    with (out / path("audit").name).open("x", encoding="utf8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    if raw is not None:
        raw.to_csv(
            out / "两端实值累计变化_仅本地.csv",
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n",
            float_format="%.15g",
        )
    return {
        "levels_checked_locally": raw is not None,
        "intervals": len(dates),
        "scores": len(scores),
        "linked": len(summary),
        "paired": len(trials),
        "max_z": audit["largest_mc_z"],
    }


def check():
    inspect_holiday()
    audit = json.loads(path("audit").read_text(encoding="utf8"))
    hashes = digest_map()
    hashes.update({path(k).relative_to(ROOT).as_posix(): digest(path(k)) for k in TABLES})
    ensure(hashes == audit["sha256_lf"], "Sources or published values changed")
    _, dates = design()
    ensure([{k: str(v) for k, v in d.items()} for d in dates] == read_csv(path("dates")), "Timing")
    for r in read_csv(path("scores")):
        ensure(min(float(r["endpoint_gain"]), float(r["remaining_gap"])) >= -TOL, "Ordered projections")
    for r in read_csv(path("paired_mc")):
        d = abs(float(r["exact_gain"]) - float(r["paired_gain"])) / (float(r["mc_se"]) + 1e-12)
        ensure(d < MC["max_abs_z"] and abs(d - float(r["abs_z"])) < TOL, "Paired calculations")
    return {
        "archive_checked": False,
        "paths_resimulated": False,
        "dates": len(dates),
        "original_gaps_preserved": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["out", "home", "synthetic"]:
        p.add_argument("--" + k, type=Path)
    args = p.parse_args()
    if bool(args.out) != bool(args.synthetic) or args.home and not args.out:
        p.error("For replays specify --synthetic and --out. --home is optional for local checks.")
    print(json.dumps(run(args.out, args.synthetic, args.home) if args.out else check()))
