"""Test domestic quote valuation against separate gross flows and external accounting."""

import argparse
import json
from itertools import pairwise, product
from math import isfinite, sqrt
from pathlib import Path
from statistics import median

from . import border_source as src
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    fingerprints,
    finish,
    months,
    private_directory,
    read,
    require,
)

SPEC = HERE / "external_scope.json"
PLAN = read(SPEC)
FILES = [*src.FILES, SPEC, Path(__file__).resolve()]
TOL = PLAN["tolerance"]
GRADES = ("battery", "technical", "last")
SOURCES = ("un", "un_alt", "book", "book_implied")


def accounting(m, x, im, ex, p):
    """Same currency throughout. Values are statistical, not dated settlements."""
    require(all(isfinite(z) and z > 0 for z in (m, x, im, ex, p)), "Units or values")
    domestic = p * (m - x)
    border = im - ex
    gap = domestic - border
    gross = im + ex
    err = abs(gap - (m * (p - im / m) + x * (ex / x - p))) / gross
    require(err < TOL, "Directional decomposition")
    return {
        "domestic": domestic,
        "border": border,
        "gap": gap,
        "gross": gross,
        "import_side": p * m - im,
        "export_side": ex - p * x,
        "identity": err,
    }


def counterpart(net_domestic, border, gap, other_trade, new_claim, old_claim, bond_price):
    """Residuals in the same unit, net foreign asset position positive for a creditor."""
    require(bond_price > 0, "Bond price")
    domestic_lc = -net_domestic
    trade_account = gap
    foreign = border
    financial = bond_price * new_claim - old_claim
    remaining = domestic_lc + trade_account + other_trade - financial
    return {
        "three_accounts": domestic_lc + trade_account + foreign,
        "domestic_budget": remaining,
        "external_budget": foreign + financial - other_trade,
    }


def valuations(source, t, side, fx, panel):
    v = panel[t]
    un = source.startswith("un")
    m, x = side["m"], side["x"]
    if source == "un_alt":
        m, x = side["m_alt"], side["x_alt"]
    elif source == "book_implied" and side["x_inconsistent"]:
        x = side["x_from_price"]
    require(
        m > x > 0 and side["m_v"] > side["x_v"] > 0,
        "Net-positive observations needed for relative comparisons",
    )
    parity = fx[t] if un else {"low": 1.0, "mean": 1.0, "high": 1.0, "last": 1.0}
    data = {
        "source": source,
        "month": t,
        "m_t": m,
        "x_t": x,
        "un_flag_m": side.get("m_estimated"),
        "un_flag_x": side.get("x_estimated"),
        "reported_net_t": side.get("net_t"),
        "input_m": side["m_v"],
        "input_x": side["x_v"],
        "currency": "USD" if un else "CNY",
        "production": v["output"],
        "observations": v["quotes"],
    }
    for grade, conversion in product(GRADES, (("mean", "last") if un else ("mean",))):
        u = parity[conversion]
        cash = accounting(m, x, side["m_v"] * u, side["x_v"] * u, v[grade])
        # A common numeraire makes the conservation checks independent of units.
        denom = v[grade] * v["output"]
        a, b, c = [cash[k] / denom for k in ("domestic", "border", "gap")]
        err = cash["identity"]
        for q, old, other in [(1, 0, b), (1, 0, 0), (0.973, 0.45, -0.2 * b)]:
            new = (old + other - b) / q
            rr = counterpart(a, b, c, other, new, old, q)
            err = max(err, max(abs(z) for z in rr.values()))
        require(err < TOL, "Payment counterpart")
        yield {
            **data,
            "price_type": grade,
            "fx_type": conversion,
            "quote": v[grade],
            "fx": u,
            **cash,
            "abs_relative": abs(cash["gap"]) / cash["border"],
            "resource_ratio": c,
            "counterpart_error": err,
        }


def envelope(m, x, im, ex, lo, hi, fxlo, fxhi):
    """Possible positive scale factors under independent price and FX dates, current flow volumes."""
    require(m > x > 0 and 0 < lo <= hi and im > ex > 0 and 0 < fxlo <= fxhi, "Interval order")
    cash_l, cash_h = im * fxlo - ex * fxhi, im * fxhi - ex * fxlo
    dom_l, dom_h = m * lo - x * hi, m * hi - x * lo
    require(dom_l > 0 and cash_l > 0, "Need sign-aware bounds outside this sample")
    a, b = cash_l / dom_h, cash_h / dom_l
    mi, mj = im * fxlo / (m * hi), im * fxhi / (m * lo)
    xi, xj = ex * fxlo / (x * hi), ex * fxhi / (x * lo)
    g, h = max(mi, xi), min(mj, xj)
    # Rebuild the required extreme scales by direct corner enumeration.
    ratios = [
        (im * u - ex * v) / (m * p - x * q)
        for p, q, u, v in product((lo, hi), (lo, hi), (fxlo, fxhi), (fxlo, fxhi))
    ]
    close(min(ratios), a)
    close(max(ratios), b)
    require(g > h or (a <= g + TOL and h <= b + TOL), "Two gross equalities imply net consistency")
    return {
        "net_lo": a,
        "net_hi": b,
        "import_lo": mi,
        "import_hi": mj,
        "export_lo": xi,
        "export_hi": xj,
        "gross_lo": g,
        "gross_hi": h,
        "net_ok": a <= 1 <= b,
        "gross_ok": g <= 1 <= h,
        "gross_overlap": g <= h,
        "remaining_gap": max(0.0, cash_l - dom_h, dom_l - cash_h),
    }


def price_bands(case, fx, panel):
    t = case["month"]
    i = src.ALL.index(t)
    rates = fx[t] if case["currency"] == "USD" else {"low": 1.0, "high": 1.0}
    for lag in PLAN["lookback"]:
        if lag > i:
            continue
        past = [panel[k] for k in src.ALL[i - lag : i + 1]]
        low, high = min(v["min"] for v in past), max(v["max"] for v in past)
        stats = envelope(
            case["m_t"],
            case["x_t"],
            case["input_m"],
            case["input_x"],
            low,
            high,
            rates["low"],
            rates["high"],
        )
        require(stats["remaining_gap"] <= abs(case["gap"]) + TOL * case["gross"], "Monthly mean in hull")
        yield {
            "source": case["source"],
            "month": t,
            "lookback": lag,
            "quote_low": low,
            "quote_high": high,
            "fx_min": rates["low"],
            "fx_max": rates["high"],
            **stats,
        }


def overlap(intervals):
    """Closed intervals. Equality at a shared endpoint counts for both."""
    n = len(intervals)
    require(
        n > 0 and all(isfinite(a) and isfinite(b) and min(a, b) > 0 for a, b in intervals), "Scale support"
    )
    valid = [(a, b) for a, b in intervals if a <= b]
    events = sorted((v, s) for lo, hi in valid for v, s in [(lo, -1), (hi, 1)])
    peak = 0
    live = 0
    for _, s in events:
        live -= s
        peak = max(peak, live)
    brute = max((sum(a <= p <= b for a, b in valid) for p, _ in valid), default=0)
    require(live == 0 and brute == peak, "Independent interval counts")
    lo = max(a for a, _ in intervals)
    hi = min(b for _, b in intervals)
    require((lo <= hi) == (peak == n), "Scale range")
    return {
        "outside_one": sum(not a <= 1 <= b for a, b in intervals),
        "unavoidable": n - peak,
        "empty": n - len(valid),
        "common_scale": lo <= hi,
        "min_factor_on_scale": max(1.0, sqrt(lo / hi)),
    }


def rectangles(rows):
    """Minimum failures allowing different constant scales for imports and exports."""
    n = len(rows)
    require(n > 0, "Empty rectangle panel")
    intervals = [[(r[k + "_lo"], r[k + "_hi"]) for r in rows] for k in ("import", "export")]
    require(all(0 < a <= b for side in intervals for a, b in side), "Empty leg interval")

    # If a set of months has a joint point, the largest lower endpoint of each
    # direction is also a joint point. The two endpoints need not be in the same month.
    def masks(spans):
        return {sum(1 << i for i, (a, b) in enumerate(spans) if a <= z <= b) for z, _ in spans}

    peak = max((a & b).bit_count() for a, b in product(*map(masks, intervals)))
    # Independent check: slice along export, then count simultaneous import intervals.
    best = 0
    left, right = intervals
    for _, v in right:
        valid = [p for p, (x, y) in zip(left, right, strict=True) if x <= v <= y]
        best = max(best, len(valid) - overlap(valid)["unavoidable"])
    require(peak == best, "Independent rectangle count")
    return n - peak


def add(rows, field):
    return sum(z[field] for z in rows)


def absolute(rows, field):
    return sum(abs(z[field]) for z in rows)


def summarize(v):
    require(len(v) > 0 and len(v) == len({r["month"] for r in v}), "Calendar")
    delta = add(v, "gap")
    ab = absolute(v, "gap")
    net = add(v, "border")
    legs = absolute(v, "import_side") + absolute(v, "export_side")
    require(0 < ab <= legs * (1 + TOL) and net > 0, "Absolute and signed differences")
    close(delta / net, add(v, "domestic") / net - 1)
    return {
        "n": len(v),
        "domestic_higher": sum(z["gap"] > 0 for z in v),
        "signed_over_net": delta / net,
        "median_abs_relative": median(z["abs_relative"] for z in v),
        "absolute_over_net": ab / net,
        "absolute_over_gross": ab / add(v, "gross"),
        "offset_across_months": 1 - abs(delta) / ab,
        "offset_across_legs": 1 - ab / legs,
        "import_abs_fraction": absolute(v, "import_side") / legs,
        "median_abs_over_domestic_output_value": median(abs(z["resource_ratio"]) for z in v),
    }


def panels(v, bands):
    totals = []
    tests = []
    for k, keys in PLAN["axes"].items():
        cal = months(*PLAN["windows"][k])
        for source in keys:
            key = {"window": k, "source": source}
            variants = [s for s in v if s["month"] in cal and s["source"] == source]
            for p, fx in product(GRADES, (("mean", "last") if source.startswith("un") else ("mean",))):
                sample = [s for s in variants if s["price_type"] == p and s["fx_type"] == fx]
                require([r["month"] for r in sample] == cal, "No silent period selection")
                totals.append({**key, "price": p, "fx": fx, **summarize(sample)})
            for lag in PLAN["lookback"]:
                sub = [
                    b for b in bands if b["month"] in cal and b["source"] == source and b["lookback"] == lag
                ]
                valid = [month for month in cal if src.ALL.index(month) >= lag]
                require([b["month"] for b in sub] == valid, "Rolling windows")
                tests.append(
                    {
                        **key,
                        "months": len(sub),
                        "missing_history": len(cal) - len(sub),
                        "lookback": lag,
                        "two_scales_unavoidable": rectangles(sub),
                        **{
                            label: overlap([(r[label + "_lo"], r[label + "_hi"]) for r in sub])
                            for label in ("net", "gross", "import", "export")
                        },
                    }
                )
    return totals, tests


def compare(v):
    left = {r["month"]: r for r in v if r["source"] == "un"}
    right = {r["month"]: r for r in v if r["source"] == "book"}
    match = []
    for t in sorted(left.keys() & right.keys()):
        a, b = left[t], right[t]
        row = {
            "month": t,
            "net_value_difference": b["border"] - a["border"],
            "net_mass_difference": (b["m_t"] - b["x_t"]) - (a["m_t"] - a["x_t"]),
        }
        for name in ("m", "x"):
            usd = a["input_" + name]
            value = b["input_" + name]
            row[name + "_implied_fx"] = value / usd
            row[name + "_cny_over_converted_minus_one"] = value / (a["fx"] * usd) - 1
        row["gap_difference"] = b["gap"] - a["gap"]
        require(
            abs(
                row["gap_difference"]
                - a["quote"] * row["net_mass_difference"]
                + row["net_value_difference"]
            )
            < TOL * a["gross"],
            "Measurement difference identity",
        )
        match.append(row)
    require([k["month"] for k in match] == months(*PLAN["windows"]["shared"]), "Source overlap")
    content = {}
    for side in ("m", "x"):
        key = side + "_cny_over_converted_minus_one"
        large = max(match, key=lambda a: abs(a[key]))
        content[side] = {
            "median_absolute": median(abs(q[key]) for q in match),
            "largest_month": large["month"],
            "largest_signed": large[key],
        }
    return content, match


def compute(home, book, fx, out):
    api, trades, parity, panel, notice, combined = src.load(home, book, fx)
    estimates = []
    bands = []
    baseline = []
    for source in SOURCES:
        inputs = api if source.startswith("un") else trades
        for month in sorted(inputs):
            rows = list(valuations(source, month, inputs[month], parity, panel))
            estimates.extend(rows)
            baseline.append(rows[0])
            bands.extend(price_bands(rows[0], parity, panel))
    aggregates, sensitivity = panels(estimates, bands)
    comparisons, errors = compare(baseline)
    flags = [q for q in baseline if q["source"] == "un" and not q["un_flag_m"] and not q["un_flag_x"]]
    record = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "source_check": notice,
        "ledger_rows": len(estimates),
        "interval_rows": len(bands),
        "matched_months": len(errors),
        "aggregate": aggregates,
        "bounds": sensitivity,
        "un_unflagged_only": summarize(flags),
        "source_disagreement": comparisons,
        "max_identity": max(x["counterpart_error"] for x in estimates),
        "observed_settlement": False,
        "identified_profit": False,
        "changed_economic_model": False,
    }
    check(record)
    return finish(
        private_directory(out),
        record,
        {
            "monthly_values.csv": estimates,
            "timing_bounds.csv": bands,
            "two_sources.csv": errors,
            "joint_jan_feb.csv": combined,
        },
    )


def check(r):
    check_hashes(r, FILES)
    require(
        r["scope"] == PLAN
        and not r["changed_economic_model"]
        and not r["identified_profit"]
        and not r["observed_settlement"]
        and r["max_identity"] < TOL,
        "Scope",
    )
    v = r["source_check"]
    require(
        v["monthly_book"] == 66
        and v["combined_periods"] == 1
        and not v["apportioned"]
        and v["un_months"] == v["import_cif"] == v["export_fob"] == 60
        and v["un_weight_flags"] == [47, 21]
        and v["un_alt_weight_flags"] == 0
        and v["un_both_unflagged"] == r["un_unflagged_only"]["n"] == 10
        and v["common_days"] + len(v["only_quote"]) == v["un_quote_days"]
        and v["common_days"] + len(v["only_fx"]) == v["un_fx_days"]
        and v["reported_export_exception"] == ["2022-10"],
        "Source calendars",
    )
    require(
        r["ledger_rows"] == 60 * 12 + 66 * 6
        and r["matched_months"] == 58
        and r["interval_rows"] == sum(2 * (60 - k) + 2 * (66 - max(0, k - 2)) for k in PLAN["lookback"]),
        "Record counts",
    )
    expected = set()
    ids = set()
    for key, sources in PLAN["axes"].items():
        for source in sources:
            expected.update((key, source, k) for k in PLAN["lookback"])
            ids.update(
                (key, source, p, f)
                for p in GRADES
                for f in (["mean", "last"] if source.startswith("un") else ["mean"])
            )
    for row in r["aggregate"]:
        k = row["window"]
        item = k, row["source"], row["price"], row["fx"]
        require(item in ids and row["n"] == len(months(*PLAN["windows"][k])), "Window or duplicate")
        ids.remove(item)
        for key in ["offset_across_months", "offset_across_legs", "import_abs_fraction"]:
            require(-TOL <= row[key] <= 1 + TOL, "Offset")
        close(abs(row["signed_over_net"]), row["absolute_over_net"] * (1 - row["offset_across_months"]))
    for row in r["bounds"]:
        key = (row["window"], row["source"], row["lookback"])
        require(key in expected, "Duplicate scale bound")
        expected.remove(key)
        cal = months(*PLAN["windows"][key[0]])
        n = row["months"]
        require(
            row["missing_history"] + n == len(cal) and n == sum(src.ALL.index(d) >= key[-1] for d in cal),
            "Price history",
        )
        for t in ["gross", "net", "import", "export"]:
            z = row[t]
            require(
                0 <= z["empty"] <= z["unavoidable"] <= z["outside_one"] <= n
                and z["common_scale"] == (z["unavoidable"] == 0)
                and z["min_factor_on_scale"] >= 1,
                "Containment",
            )
        require(
            max(row["import"]["unavoidable"], row["export"]["unavoidable"])
            <= row["two_scales_unavoidable"]
            <= row["gross"]["unavoidable"],
            "Joint scale bound",
        )
        for t in ["outside_one", "unavoidable"]:
            require(row["net"][t] <= row["gross"][t], "Net vs gross")
    require(not expected and not ids, "Missing cells")
    for src_name in SOURCES:
        group = [z for z in r["bounds"] if z["source"] == src_name and z["window"] == "common_lags"]
        for lo, hi in pairwise(group):
            require(hi["two_scales_unavoidable"] <= lo["two_scales_unavoidable"], "Two scales")
            for label in ("net", "gross", "import", "export"):
                require(
                    all(hi[label][k] <= lo[label][k] for k in ["outside_one", "unavoidable", "empty"]),
                    "Fixed-calendar timing relaxation",
                )


def verify():
    r = read(audit("external"))
    check(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("home", "book", "fx", "out"):
        cli.add_argument("--" + key, type=Path)
    args = cli.parse_args()
    require(len({bool(v) for v in vars(args).values()}) == 1, "Provide all paths or none")
    r = compute(**vars(args)) if args.home else verify()
    print(json.dumps({k: r[k] for k in ("ledger_rows", "interval_rows", "matched_months", "max_identity")}))
