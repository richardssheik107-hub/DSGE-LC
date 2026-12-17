"""Ex post unit-value accounting. Run in a fresh local output directory."""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path
from statistics import median

F = Path(__file__).resolve().parent
SCOPE = json.loads((F / "scope.json").read_text(encoding="utf-8"))
CORE = tuple(SCOPE["primary_pair"])
SOURCE_HASHES = {}


def verify(ok, label):
    if not ok:
        raise ValueError(label)


def near(x, y, atol=2e-7):
    verify(math.isclose(x, y, abs_tol=atol, rel_tol=2e-11), f"{x} versus {y}")


def h(blob):
    return hashlib.sha256(blob).hexdigest()


def data(path, sha, tag):
    raw = path.read_bytes()
    verify(h(raw) == sha, "digest " + tag)
    SOURCE_HASHES[tag] = sha
    if path.suffix == ".json":
        return json.loads(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def source(repo, filename):
    blob = subprocess.check_output(["git", "-C", str(repo), "show", SCOPE["anchor"] + ":" + filename])
    SOURCE_HASHES[filename] = h(blob)
    return json.loads(blob)


def save_json(f, x):
    with f.open("x", encoding="utf-8", newline="\n") as dst:
        json.dump(x, dst, ensure_ascii=False, allow_nan=False, indent=2)
        dst.write("\n")


def table(f, rows):
    verify(rows, f.name)
    with f.open("x", encoding="utf-8-sig", newline="") as dst:
        w = csv.DictWriter(dst, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            verify(r.keys() == rows[0].keys(), "schema")
            w.writerow(r)


def load_inputs(repo, base):
    ext = source(repo, "docs/validation/lc_evidence_external_20261216.json")
    dates = source(repo, "docs/validation/lc_evidence_trade_dates_20261216.json")
    records = source(repo, "references/lc_phase1_trade_extra_20261216.json")
    prev = source(repo, "docs/validation/lc_phase1_trade_extra_20261216.json")

    def check_local(stage, a, k):
        return data(base / stage / k, a["local_sha256"][k], stage + "/" + k)

    v = check_local("40_贸易货值与预算", ext, "monthly_values.csv")
    b = check_local("40_贸易货值与预算", ext, "timing_bounds.csv")
    days = check_local("42_贸易发布时点", dates, "publication_dates.csv")
    by_month = {r["month"]: r for r in days}
    verify(len(v) == 1116 and len(b) == 1186 and len(by_month) == len(days) == 69, "Table sizes")
    led = {}
    for row in v:
        if row["fx_type"] != "mean":
            continue
        a = row["source"], row["month"], row["price_type"]
        verify(a not in led, "duplicate quote")
        led[a] = {
            k: float(row[k])
            for k in ("m_t", "x_t", "input_m", "input_x", "fx", "quote", "domestic", "border", "gap")
        }
        r = led[a]
        near(r["domestic"], r["quote"] * (r["m_t"] - r["x_t"]))
        near(r["border"], (r["input_m"] - r["input_x"]) * r["fx"])
        near(r["gap"], r["domestic"] - r["border"], 1e-4)
        verify(r["border"] > 0 and r["m_t"] > r["x_t"] > 0, "flow signs")
    ranges = {
        r["month"]: {k: float(r[k]) for k in ["quote_low", "quote_high", "fx_min", "fx_max"]}
        for r in b
        if r["source"] == "un" and r["lookback"] == "0"
    }
    verify(len(ranges) == 60, "interval inputs")
    ref = {r["file"]: r for r in records}
    root = base.parent / "补采_贸易分国别"
    raw = root / "原件"
    lookup = data(raw / "partners.json", ref["partners.json"]["sha256"], "partners.json")
    names = {k["id"]: k["text"] for k in lookup["results"]}
    verify((names[152], names[32], names[156]) == ("Chile", "Argentina", "China"), "partner coding")
    file = "分国别与世界合计.csv"
    vb = data(root / "数据表" / file, prev["local_sha256"][file], file)
    comparison = {(r["month"], int(r["partner"])): r for r in vb if r["flow"] == "M"}
    items = {}
    for m in sorted(ranges):
        f = m.replace("-", "") + ".json"
        month = data(raw / f, ref[f]["sha256"], f)
        verify(not month["error"] and month["count"] == ref[f]["rows"] == len(month["data"]), "API count")
        rows = {}
        for r in month["data"]:
            if r["flowCode"] != "M":
                continue
            j = r["partnerCode"]
            verify(
                j not in rows
                and r["period"] == m.replace("-", "")
                and r["reporterCode"] == 156
                and r["partner2Code"] == 0
                and r["cmdCode"] == "283691"
                and r["typeCode"] == "C"
                and r["freqCode"] == "M"
                and r["customsCode"] == "C00"
                and r["motCode"] == 0
                and r["isOriginalClassification"]
                and r["classificationCode"] == ("H5" if m < "2022-01" else "H6"),
                "trade key",
            )
            verify(
                r["qtyUnitCode"] == r["altQtyUnitCode"] == 8
                and r["altQty"] >= 0
                and r["netWgt"] > 0
                and r["primaryValue"] == r["cifvalue"] > 0
                and not r["isAltQtyEstimated"],
                "units or CIF",
            )
            old = comparison.pop((m, j))
            verify(
                old["partner_name"] == names[j] and str(r["isNetWgtEstimated"]) == old["isNetWgtEstimated"],
                "partner",
            )
            for k in ("primaryValue", "netWgt", "altQty"):
                near(float(old[k]), r[k])
            rows[j] = r
        world = rows.pop(0)
        for k, tol in (("primaryValue", 1e-5), ("netWgt", 0.01), ("altQty", 1e-5)):
            verify(abs(world[k] - math.fsum(a[k] for a in rows.values())) <= tol, "world reconciliation")
        for k, choice in zip(["netWgt", "altQty"], ["un", "un_alt"], strict=True):
            v = led[(choice, m, "battery")]
            near(v["input_m"], world["primaryValue"])
            near(v["m_t"], world[k] / 1000)
        verify(all(q in rows for q in CORE), "core origins not observed")
        items[m] = (world, rows)
    verify(not comparison and sum(len(z) for _, z in items.values()) == 424, "leftover imports")
    return items, led, ranges, by_month, ext, names


def make_period(pair, k, fx, group):
    w, a = pair
    pooled = defaultdict(lambda: [0.0, 0.0])
    for j, r in a.items():
        cells = pooled[j if not group or j in CORE else -1]
        cells[0] += r[k] / 1000
        cells[1] += r["cifvalue"]
    total = math.fsum(t[0] for t in pooled.values())
    cash = math.fsum(t[1] for t in pooled.values())
    cells = {j: (v / total, usd / total, usd / v if v > 0 else None) for j, (v, usd) in pooled.items()}
    near(math.fsum(x[0] for x in cells.values()), 1)
    if group:
        verify(
            set(cells) == {*CORE, -1} and all(x[0] > 0 for x in cells.values()), "positive pooled shares"
        )
    usd = cash / total
    world = w["cifvalue"] / (w[k] / 1000)
    return {"cells": cells, "q": total, "u": usd, "fx": fx, "cny": world * fx, "round": (world - usd) * fx}


def decompose(a, b):
    """Exact centered midpoint. Missing or zero weights retain their value contributions."""
    old, new = a["cells"], b["cells"]
    origin = set(old) | set(new)
    usd = (a["u"] + b["u"]) / 2
    rate = (a["fx"] + b["fx"]) / 2
    vals = {"within": 0.0, "mix": 0.0, "entry": 0.0, "exit": 0.0, "zero": 0.0}
    price0 = price1 = mix0 = mix1 = 0.0
    for j in sorted(origin):
        s0, c0, p0 = old.get(j, (0, 0, None))
        s1, c1, p1 = new.get(j, (0, 0, None))
        target = rate * ((c1 - s1 * usd) - (c0 - s0 * usd))
        if p0 is not None and p1 is not None:
            area = rate * (p1 - p0) * (s0 + s1) / 2
            share = rate * (s1 - s0) * ((p0 + p1) / 2 - usd)
            near(area + share, target)
            vals["within"] += area
            vals["mix"] += share
            price0 += rate * s0 * (p1 - p0)
            price1 += rate * s1 * (p1 - p0)
            mix0 += rate * (p0 - usd) * (s1 - s0)
            mix1 += rate * (p1 - usd) * (s1 - s0)
        else:
            which = (
                "zero"
                if (j in old and s0 == 0) or (j in new and s1 == 0)
                else "entry"
                if j not in old
                else "exit"
            )
            vals[which] += target
    other = vals["entry"] + vals["exit"] + vals["zero"]
    target = rate * (b["u"] - a["u"])
    near(math.fsum(vals.values()), target)
    near(price0 + mix1 + other, target)
    near(price1 + mix0 + other, target)
    vals["fx"] = usd * (b["fx"] - a["fx"])
    vals["round"] = b["round"] - a["round"]
    diff = b["cny"] - a["cny"]
    error = diff - math.fsum(vals.values())
    near(error, 0)
    return {
        "change": diff,
        **vals,
        "other": other,
        "within_old_shares": price0,
        "within_new_shares": price1,
        "mix_old_prices": mix0,
        "mix_new_prices": mix1,
        "error": error,
    }


def overlaps(ranges):
    bounds = sorted({x for z in ranges for x in z})
    peak = max(sum(a <= x <= b for a, b in ranges) for x in bounds)
    live = best = 0
    for _, v in sorted((x, k) for z in ranges for x, k in zip(z, (-1, 1), strict=True)):
        live -= v
        best = max(live, best)
    verify(peak == best and live == 0, "closed intervals")
    return len(ranges) - peak


def envelope(r, px, daily, mode):
    """Fixed CIF values per tonne. Never a prediction of feasible quantities."""
    u = r["cells"]
    if mode == "core":
        s = sum(u[j][0] for j in CORE)
        corners = [s * u[j][2] + u[-1][1] for j in CORE]
    elif mode == "all3":
        corners = [u[j][2] for j in u]
    elif mode == "observed":
        corners = [r["u"]]
    else:
        raise ValueError(mode)
    # Carry the world minus partner rounding in USD/t as a constant in the stress interval.
    lo, hi = (v + r["round"] / r["fx"] for v in (min(corners), max(corners)))
    a, b = lo * r["fx"], hi * r["fx"]
    low = lo * daily["fx_min"]
    high = hi * daily["fx_max"]
    verify(0 < low <= a <= r["cny"] + 1e-6 and b + 1e-6 >= r["cny"] and b <= high, "FX or unit price")
    p, q = daily["quote_low"], daily["quote_high"]
    verify(0 < p <= px <= q, "domestic hull")
    return {
        "low": a,
        "high": b,
        "outside": int(px < a - 1e-7 or px > b + 1e-7),
        "min_gap": max(0, a - px, px - b),
        "flex_outside": int(low > q + 1e-7 or high < p - 1e-7),
        "factor_lo": low / q,
        "factor_hi": high / p,
    }


def report(v):
    sums = {k: math.fsum(abs(x[k]) for x in v) for k in v[0] if k not in ("month", "scope", "quantity")}
    return {
        "n": len(v),
        "abs_sums": sums,
        "abs_mean": {k: total / len(v) for k, total in sums.items()},
        "max_error": max(abs(row["error"]) for row in v),
    }


def ratio(rows):
    tot = lambda k: math.fsum(r[k] for r in rows)
    v = tot("border")
    g = tot("gap")
    z = math.fsum(abs(r["gap"]) for r in rows)
    return {
        "n": len(rows),
        "signed": g / v,
        "absolute": z / v,
        "median": median(abs(r["gap"]) / r["border"] for r in rows),
        "cancellation": 1 - abs(g) / z,
        "positive": sum(r["gap"] > 0 for r in rows),
    }


def bounds(v):
    return [min(v), max(v)]


def net_check(led, ext, dates):
    monthly = []
    windows = []
    omitted = []
    summary = []
    for win, (start, end) in SCOPE["windows"].items():
        for s, grade in product(SCOPE["sources"][win], SCOPE["grades"]):
            meta = {"window": win, "source": s, "grade": grade}
            pairs = [(m, led[s, m, grade]) for m in sorted(dates) if start <= m <= end]
            a = [r for _, r in pairs]
            n = len(a)
            totals = ratio(a)
            [raw] = [
                d
                for d in ext["aggregate"]
                if (d["source"], d["window"], d["price"], d["fx"]) == (s, win, grade, "mean")
            ]
            verify(n == raw["n"] and totals["positive"] == raw["domestic_higher"], "calendar or sign")
            for k, l in zip(
                ("signed", "absolute", "median", "cancellation"),
                ("signed_over_net", "absolute_over_net", "median_abs_relative", "offset_across_months"),
                strict=True,
            ):
                near(totals[k], raw[l], 1e-12)
            leave = []
            for i, (m, r) in enumerate(pairs):
                rest = ratio(a[:i] + a[i + 1 :])
                near(
                    rest["signed"],
                    (math.fsum(z["gap"] for z in a) - r["gap"])
                    / (math.fsum(z["border"] for z in a) - r["border"]),
                    1e-12,
                )
                leave.append({**meta, "omitted": m, **rest})
                monthly.append(
                    {
                        **meta,
                        "month": m,
                        **r,
                        "relative": r["gap"] / r["border"],
                        "cn_schedule": dates[m]["cn_schedule"],
                        "cn_basis": dates[m]["cn_evidence"],
                        "un_listed": dates[m]["un_earliest_listed"],
                    }
                )
            years = [
                {**meta, "start": pairs[i][0], "end": pairs[i + 11][0], **ratio(a[i : i + 12])}
                for i in range(n - 11)
            ]
            omitted.extend(leave)
            windows.extend(years)
            summary.append(
                {
                    **meta,
                    **totals,
                    "omit_signed": bounds([r["signed"] for r in leave]),
                    "omit_absolute": bounds([r["absolute"] for r in leave]),
                    "roll_signed": bounds([r["signed"] for r in years]),
                    "roll_count": len(years),
                }
            )
    return monthly, omitted, windows, summary


def build(items, led, daily, dates):
    labels = sorted(items)
    summaries = []
    intervals = []
    movement = []
    period = []
    country = {}
    for k in SCOPE["check_quantity"]:
        gross = {m: make_period(items[m], k, led["un", m, "battery"]["fx"], True) for m in labels}
        indiv = {m: make_period(items[m], k, gross[m]["fx"], False) for m in labels}
        country[k] = {}
        base = labels[:12]
        wt = {
            g: math.fsum(gross[m]["cells"][g][0] * gross[m]["q"] for m in base)
            / math.fsum(gross[m]["q"] for m in base)
            for g in [*CORE, -1]
        }
        near(sum(wt.values()), 1)
        for m in labels:
            r = gross[m]
            near(r["cny"], indiv[m]["cny"])
            choice = "un" if k == "netWgt" else "un_alt"
            source = led[choice, m, "battery"]
            near(r["cny"], source["input_m"] * source["fx"] / source["m_t"])
            c = r["cells"]
            s = math.fsum(c[u][0] for u in CORE)
            fixed = math.fsum(wt[u] * c[u][2] for u in wt) * r["fx"] + r["round"]
            cn = indiv[m]["cells"].get(156, (0, 0, None))[0]
            record = {
                "quantity": k,
                "month": m,
                "cny": r["cny"],
                "quote": source["quote"],
                "core_share": s,
                "chile": c[152][0],
                "argentina": c[32][0],
                "other": c[-1][0],
                "within_other_china": cn,
                "core_value": sum(c[u][1] for u in CORE) / r["u"],
                "m_t": r["q"],
                "m_usd": r["u"] * r["q"],
                "fixed_2020": fixed,
                "actual_minus_fixed": r["cny"] - fixed,
                "gap_per_t": source["quote"] - r["cny"],
                "gap_fixed": source["quote"] - fixed,
                "world_rounding": r["round"],
                "fx": r["fx"],
                "net_estimated": items[m][0]["isNetWgtEstimated"],
                "cn_schedule": dates[m]["cn_schedule"],
                "un_listed": dates[m]["un_earliest_listed"],
            }
            country[k][m] = record
            period.append(record)
            for grade in SCOPE["grades"]:
                px = led["un", m, grade]["quote"]
                seq = []
                for mode in ("observed", "core", "all3"):
                    test = envelope(r, px, daily[m], mode)
                    intervals.append({"month": m, "quantity": k, "mode": mode, "grade": grade, **test})
                    seq.append(test)
                for z, y in pairwise(seq):
                    verify(
                        y["min_gap"] <= z["min_gap"] + 1e-6
                        and y["factor_lo"] <= z["factor_lo"] + 1e-8
                        and y["factor_hi"] >= z["factor_hi"] - 1e-8,
                        "nested hull",
                    )
        for scope, db in (("three", gross), ("unpooled", indiv)):
            for x, y in pairwise(labels):
                row = decompose(db[x], db[y])
                rev = decompose(db[y], db[x])
                for k1, k2 in (
                    ("within", "within"),
                    ("mix", "mix"),
                    ("fx", "fx"),
                    ("entry", "exit"),
                    ("exit", "entry"),
                    ("zero", "zero"),
                    ("within_old_shares", "within_new_shares"),
                ):
                    near(row[k1], -rev[k2])
                movement.append({"month": y, "scope": scope, "quantity": k, **row})
        for win in ("un_full", "common_lags", "market_overlap"):
            start, end = SCOPE["windows"][win]
            z = [country[k][m] for m in labels if start <= m <= end]
            value = sum(r["m_usd"] for r in z)
            tons = sum(r["m_t"] for r in z)
            r = {
                "quantity": k,
                "window": win,
                "n": len(z),
                "core_share": sum(z0["core_share"] * z0["m_t"] for z0 in z) / tons,
                "china_share": sum(z0["within_other_china"] * z0["m_t"] for z0 in z) / tons,
                "core_value_share": sum(z0["core_value"] * z0["m_usd"] for z0 in z) / value,
                "core_min": min(z0["core_share"] for z0 in z),
                "mean_gap": sum(abs(z0["gap_per_t"]) for z0 in z) / len(z),
                "max_round": max(abs(z0["world_rounding"]) for z0 in z),
                "fixed_2020_shares": {str(q): v for q, v in wt.items()},
            }
            if win != "un_full":
                r["fixed_mean_gap"] = sum(abs(z0["gap_fixed"]) for z0 in z) / len(z)
                r["mean_composition_difference"] = sum(abs(z0["actual_minus_fixed"]) for z0 in z) / len(z)
                r["same_sign"] = sum(z0["gap_fixed"] * z0["gap_per_t"] > 0 for z0 in z)
            for scope in ("three", "unpooled"):
                lines = [
                    q
                    for q in movement
                    if q["scope"] == scope and q["quantity"] == k and start < q["month"] <= end
                ]
                verify(len(lines) == len(z) - 1, "adjacent months")
                near(sum(a["change"] for a in lines), z[-1]["cny"] - z[0]["cny"])
                r[scope] = report(lines)
            r["bounds"] = []
            for grade, mode in product(SCOPE["grades"], ("observed", "core", "all3")):
                lines = [
                    t
                    for t in intervals
                    if t["quantity"] == k
                    and t["mode"] == mode
                    and t["grade"] == grade
                    and start <= t["month"] <= end
                ]
                verify(len(lines) == len(z), "hull sample")
                unav = overlaps([(a["factor_lo"], a["factor_hi"]) for a in lines])
                fail = sum(a["flex_outside"] for a in lines)
                raw = sum(a["outside"] for a in lines)
                verify(unav <= fail <= raw, "nested flexibility")
                r["bounds"].append(
                    {
                        "grade": grade,
                        "mode": mode,
                        "outside": raw,
                        "flex_outside": fail,
                        "scale_unavoidable": unav,
                        "mean_gap_min": sum(a["min_gap"] for a in lines) / len(z),
                    }
                )
            summaries.append(r)
    return period, movement, intervals, summaries


def main(repo, base, out):
    verify(
        out.resolve().is_relative_to(base.parent.resolve()) and not out.exists(),
        "fresh private folder under research root",
    )
    items, led, intervals, dates, ext, names = load_inputs(repo, base)
    a, b, c, net = net_check(led, ext, dates)
    d, e, f, report = build(items, led, intervals, dates)
    rows = [(m, j, r) for m, (_, a1) in items.items() for j, r in a1.items()]
    core_rows = [r for _, j, r in rows if j in CORE]
    verify(
        len(core_rows) == 120
        and all(
            r["isReported"] and not r["isNetWgtEstimated"] and r["netWgt"] == r["altQty"] for r in core_rows
        ),
        "core source and weights",
    )
    stats = {
        "core_names": [names[j] for j in CORE],
        "core_reported_no_weight_flag": len(core_rows),
        "partner_rows": len(rows),
        "n_origins": len({j for _, j, _ in rows}),
        "zero_alt_qty_count": sum(r["altQty"] == 0 for _, _, r in rows),
        "net_partner_est": sum(r["isNetWgtEstimated"] for _, _, r in rows),
        "china_listed_months": sum(j == 156 for _, j, _ in rows),
        "zero_alt_value_fraction": sum(r["primaryValue"] for _, _, r in rows if r["altQty"] == 0)
        / sum(r["primaryValue"] for _, _, r in rows),
    }
    out.mkdir(parents=True, exist_ok=False)
    src = {
        "逐月净额.csv": a,
        "逐一留出.csv": b,
        "滚动十二个月.csv": c,
        "来源构成.csv": d,
        "单位货值逐期分解.csv": e,
        "计价范围.csv": f,
    }
    for k, records in src.items():
        table(out / k, records)
    out_info = {
        k: {"sha256": h((out / k).read_bytes()), "rows": len(records)} for k, records in src.items()
    }
    summary = {
        "commit": SCOPE["anchor"],
        "scope": h((F / "scope.json").read_bytes()),
        "script": h(Path(__file__).read_bytes()),
        "inputs": SOURCE_HASHES,
        "files": out_info,
        "checks": stats,
        "valuation": net,
        "origins": report,
    }
    save_json(out / "汇总.json", summary)
    print("Checked", stats)
    print({k: t["rows"] for k, t in out_info.items()})
    print("Result SHA256", h((out / "汇总.json").read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--repo", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=F.parent)
    cli.add_argument("--out", type=Path, required=True)
    main(**vars(cli.parse_args()))
