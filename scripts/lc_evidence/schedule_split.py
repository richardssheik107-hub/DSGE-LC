"""Exact price/output cross-products across plan vintages. No estimation or imputation."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_bounds as db, forward_orders as fo, outlook_levels as lv
from .record import (VERIFY, check_hashes, close, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY / "lc_evidence_schedule_split_20261220.json"
FILES = [Path(__file__).resolve(), lv.OUT, lv.prior.OUT, lv.edge.OUT, fo.OUT, db.OUT,
         Path(lv.prior.__file__), Path(db.omit.__file__), Path(fo.sc.__file__), fo.sc.SPEC]
PIECES = ("plan", "miss", "version")
PHYSICAL = ("plans_change", "miss_now", "undo_previous", "version_levels")


def panel(base):
    folder = base / "生产决策_20261220/产量预期"

    def source(p, ref):
        return rows(p, read(ref)["local_sha256"][p.name])

    raw = source(folder / "核算/clock.csv", lv.prior.OUT)
    legs = mapped(source(folder / "双端归属/legs.csv", lv.edge.OUT), "month")
    levels = mapped(source(folder / "实物量级/levels.csv", lv.OUT), "month")
    files = source(base / "合同与生产_20261220/前瞻对照/正式核验/inputs.csv", fo.OUT)
    obs = mapped([r for r in files if r["target"] == "now"], "month")
    require([r["month"] for r in raw] == months("2022-11", "2025-09") and
            list(legs) == list(obs) == months("2022-11", "2025-03"), "Monthly support")
    core = db.omit.inputs(base)[1]
    allrows = []
    for i, r in enumerate(raw):
        m = r["month"]
        x, q = float(r["real"]), float(r["book"])
        if i:
            close(core[i-1, 0], x)
            close(core[i-1, 1], q)
        row = dict(month=m, price=x, book=q, issue=r["reported"], release=r["release"],
                   lag_price=float(raw[i-1]["real"]) if i else None, status=r["status"],
                   split=r["split"] == "True", range_plan=r["status"] == "range")
        if m in obs:
            v = obs[m]
            require(v["issue"] == row["issue"] < row["release"] == v["release"] and
                    v["quote_end"] < v["issue"][:10] and v["sha"] == r["sha256"], "Issue")
            if i:
                require(raw[i-1]["actual_sha256"] == r["sha256"] and
                        raw[i-1]["release"] == r["reported"], "Joint report")
                close(float(v["previous"]), float(raw[i-1]["actual_pct"]))
            a, b, h = (float(r[k]) for k in ("low", "high", "forecast_half_pp"))
            y, e = float(r["actual_pct"]), float(r["half_pp"])
            close(float(v["lc_plan"]), (a+b)/2)
            close(float(v["y"]), y)
            p, low, high, first, ylo, yhi = np.log1p(np.array(
                [(a+b)/2, a-h, b+h, y, y-e, y+e])/100)
            parts = {key: float(legs[m][key]) for key in lv.edge.LABELS}
            close(sum(parts.values()), x)
            row.update(plan=p, miss=first-p, version=q-first, low=low, high=high, ylo=ylo,
                       yhi=yhi, spot_before=float(v["spot"])/100, cutoff=v["quote_end"], **parts)
        else:
            require(not r["low"] and not r["high"], "Unexpected numeric outlook")
        allrows.append(row)
    pairs = []
    for prev, row in zip(allrows, allrows[1:]):
        if row["month"] not in obs:
            continue
        a, b = levels.get(prev["month"]), levels.get(row["month"])
        if not (a and b) or "True" in (a["omitted"], b["omitted"]):
            continue
        close(float(a["actual_t"]), float(b["lag"]))
        close(float(a["real"]), row["lag_price"])
        close(float(b["real"]), row["price"])
        f0, f1 = [float(item["projected_t"]) for item in (a, b)]
        q0, q1 = [float(item["actual_t"]) for item in (a, b)]
        pair = dict(row, plans_change=np.log(f1/f0), miss_now=np.log(q1/f1),
                    undo_previous=-np.log(q0/f0), version_levels=row["book"]-np.log(q1/q0),
                    comparable=a["compatible"] == b["compatible"] == "True")
        close(pair["plans_change"] + pair["undo_previous"], float(b["forecast"]))
        close(sum(pair[k] for k in PHYSICAL), row["book"])
        for lag, src in enumerate((b, a)):
            for label, qty in [("forecast", "projected_t"), ("actual", "actual_t")]:
                pair[f"{label}{lag}"] = float(src[qty])
                pair[f"{label}{lag}_half"] = float(src[label+"_half"])
        pairs.append(pair)
    require([r["month"] for r in allrows[1:] if "plan" in r] == months("2022-12", "2025-03"),
            "Forecast window")
    return allrows[1:], pairs


def col(rows_, key):
    return np.array([r[key] for r in rows_], float)


def dot(x, y):
    return float(np.dot(x, y))


def norm(x):
    return float(np.linalg.norm(x))


def center(x):
    return x - np.mean(x, axis=0)


def full(rows_, lag):
    """Full 46i denominator and means; omitted months remain in their original positions."""
    x, q = (center(col(rows_, k)) for k in ("price", "book"))
    scale = norm(x) * norm(q)
    w, a = x[:len(x)-lag] / scale, q[lag:]
    support = rows_[lag:]
    ix = np.array(["plan" in r for r in support])
    use = [r for r in support if "plan" in r]
    pieces = {key: dot(w[ix], center(col(use, key))) for key in PIECES}
    missing = dot(w[~ix], center(a[~ix]))
    group = float(w[ix].sum()*a[ix].mean() + w[~ix].sum()*a[~ix].mean())
    total = dot(w, a)
    close(sum(pieces.values()) + missing + group, total)
    return dict(n=len(a), matched=len(use), scores=pieces, missing=missing, group=group,
                total=total, scaled_crossproduct=total*scale*10000/(len(q)-1))


def project(rows_, mode):
    n = len(rows_)
    if mode == "months":
        design = np.eye(12)[[int(r["month"][5:])-1 for r in rows_]]
    elif mode == "cycle":
        design = np.array([[1, *fo.sc.calendar_features(r["month"]).values()] for r in rows_])
    else:
        require(mode == "raw", "Projection choice")
        design = np.ones((n, 1))
    return np.eye(n)-design @ np.linalg.pinv(design)


def bounds(w, sample):
    lower, upper = [col(sample, k) for k in ("low", "high")]
    ylo, yhi = [col(sample, k) for k in ("ylo", "yhi")]
    q = col(sample, "book")
    return {k: lv.prior.linear_range(w, lo, hi) for k, lo, hi in [
        ("plan", lower, upper), ("miss", ylo-upper, yhi-lower),
        ("version", q-yhi, q-ylo), ("miss_plus_version", q-upper, q-lower)]}


def score(sample, xkey, mode="raw", parts=PIECES, check=False):
    h = project(sample, mode)
    x = h @ col(sample, xkey)
    q = h @ col(sample, "book")
    denom = norm(x)*norm(q)
    require(denom > 1e-12 and np.max(abs(h@h-h)) < 1e-10, "Projection")
    w = x/denom
    scale = denom*10000/(len(x)-1)
    result = {k: dot(w, col(sample, k)) for k in parts}
    total = dot(w, q)
    close(sum(result.values()), total, 1e-10)
    if mode == "raw":
        matrix = np.cov(np.array([col(sample, k) for k in [xkey, "book", *parts]])*100)
        for ref, value in zip(matrix[0, 1:], [total, *result.values()], strict=True):
            close(ref, value*scale, 1e-9)
    rec = dict(n=len(q), df=round(float(h.trace())), scores=result, total=total, scale=scale)
    if check:
        if parts == PIECES:
            rec["bounds"] = bounds(w, sample)
        if mode == "raw":
            omitted = [score(sample[:i]+sample[i+1:], xkey, mode, parts) for i in range(len(q))]
            rec["leave"] = {k: [min(a), max(a)] for k in parts
                            for a in [[r["scores"][k] for r in omitted]]}
    return rec


def reversal(pairs):
    prior = -col(pairs, "undo_previous")
    x = center(prior)
    def slope(target):
        return dot(x, center(target))/dot(x, x)
    delta = col(pairs, "plans_change")
    miss = col(pairs, "miss_now")
    plan_growth = delta-prior
    a, b = slope(delta), slope(miss)
    close(slope(plan_growth), a-1)
    close(slope(plan_growth+miss), a-1+b)
    return dict(plan_change=a, next_plan_growth=a-1, next_miss=b,
                next_actual_growth=a-1+b)


def bridge(sample, inside, key):
    """Group-centered cross-products, retaining the change in group means."""
    include = {r["month"] for r in inside}
    valid = np.array([r["month"] in include for r in sample])
    x = center(col(sample, key))
    w = x/(norm(x)*norm(center(col(sample, "book"))))
    result = {}
    for k in PIECES:
        z = center(col(sample, k))
        terms = [dot(w[mask], center(z[mask])) for mask in (valid, ~valid)]
        result[k] = dict(covered=terms[0], uncovered=terms[1],
                         means=float(w[valid].sum()*z[valid].mean() + w[~valid].sum()*z[~valid].mean()))
    return result


def precision(sample, key):
    """One variable per printed level, even if the same report enters two adjacent changes."""
    x = center(col(sample, key))
    w = x/(norm(x)*norm(center(col(sample, "book"))))
    ledger = {}
    for u, r in zip(w, sample, strict=True):
        for lag, m in enumerate((r["month"], fo.sc.lag_month(r["month"]))):
            for item in ("actual", "forecast"):
                level, half = r[f"{item}{lag}"], r[f"{item}{lag}_half"]
                require(level > half >= 0, "Level precision")
                state = ledger.setdefault((item, m), (level, half, np.zeros(4)))
                require(state[:2] == (level, half), "Inconsistent repeated quantity")
                sign = 1 if item == "forecast" else -1
                state[2][0 if item == "forecast" else 3] += (1-2*lag)*sign*u
                state[2][1+lag] -= (1-2*lag)*sign*u
    span = np.zeros((2, 4))
    for value, half, coefficients in ledger.values():
        ends = np.outer(np.log1p(np.array([-half, half])/value), coefficients)
        span += np.sort(ends, axis=0)
    return {part: (dot(w, col(sample, part)) + span[:, i]).tolist()
            for i, part in enumerate(PHYSICAL)}


def adjacent_blocks(sample, key):
    scores = []
    for i in range(len(sample)-1):
        require(fo.sc.lag_month(sample[i+1]["month"]) == sample[i]["month"], "Calendar gap")
        scores.append(score(sample[:i] + sample[i+2:], key)["scores"])
    return {k: [min(x[k] for x in scores), max(x[k] for x in scores)] for k in PIECES}


def residual_price(sample, xkey, other, parts):
    """Retain the original denominator, project only price. This is a retrospective contrast."""
    x, z, q = [center(col(sample, k)) for k in (xkey, other, "book")]
    shared = dot(x, z)/dot(z, z)*z
    w = (x-shared)/(norm(x)*norm(q))
    close(dot(w, z), 0)
    rec = dict(scores={k: dot(w, col(sample, k)) for k in parts}, net=dot(w, q),
               shared=dot(shared, q)/(norm(x)*norm(q)))
    close(sum(rec["scores"].values()), rec["net"])
    return rec


def study(records, pairs):
    fullset = {key: full(records, i) for i, key in enumerate(("price", "lag_price"))}
    primary = [r for r in records if "plan" in r]
    timely = [r for r in primary if r["split"]]
    eligible = [r for r in primary if r["issue"][:7] == r["month"]]
    coherent = [r for r in pairs if r["comparable"]]
    panels = dict(all=primary, split=timely, current_month_issue=eligible,
                  no_q1=[r for r in primary if int(r["month"][5:]) > 3],
                  point=[r for r in primary if not r["range_plan"]],
                  months=primary, cycle=primary, adjacent=pairs, aligned=coherent)
    panels["same_dates"] = pairs
    panels["other_dates"] = [r for r in primary if r["month"] not in {p["month"] for p in pairs}]
    result = {}
    for tag, sample in panels.items():
        mode = tag if tag in ("cycle", "months") else "raw"
        parts = PHYSICAL if tag in ("adjacent", "aligned") else PIECES
        result[tag] = {k: score(sample, k, mode, parts, True) for k in ("price", "lag_price")}
    result["strict_quotes"] = {"spot_before": score(timely, "spot_before", check=True)}
    legs = {}
    for sample, key in [(timely, "split"), (pairs, "adjacent")]:
        parts = PHYSICAL if key == "adjacent" else PIECES
        denom = norm(center(col(sample, "price"))) * norm(center(col(sample, "book")))
        legs[key] = {j: {k: dot(center(col(sample, j)), center(col(sample, k)))/denom
                         for k in parts} for j in lv.edge.LABELS}
    leave = [reversal(pairs[:i]+pairs[i+1:]) for i in range(len(pairs))]
    reversal_bounds = {k: [min(r[k] for r in leave), max(r[k] for r in leave)] for k in leave[0]}
    extras = {}
    for key, other in (("price", "lag_price"), ("lag_price", "price")):
        extras[key] = dict(precision=precision(pairs, key), split=bridge(primary, pairs, key),
                           blocks=adjacent_blocks(primary, key),
                           all_net=residual_price(primary, key, other, PIECES),
                           pair_net=residual_price(pairs, key, other, PHYSICAL))
    return dict(sha256_lf=fingerprints(FILES), full=fullset, panels=result, timing=legs, extras=extras,
                previous_miss=dict(all=reversal(pairs), aligned=reversal(coherent), leave=reversal_bounds))


def validate(v):
    check_hashes(v, FILES)
    empirical = read(db.OUT)["empirical"]["full"]
    counts = dict(all=28, split=24, current_month_issue=26, no_q1=19, point=24, months=28,
                  cycle=28, adjacent=16, aligned=15, same_dates=16, other_dates=12, strict_quotes=24)
    require(set(counts) == set(v["panels"]), "Subsets")
    for name, panels in v["panels"].items():
        for r in panels.values():
            require(r["n"] == counts[name] and r["scale"] > 0 and r["df"] == {"months": 16, "cycle": 22}.get(name, r["n"]-1),
                    "Projection")
            close(sum(r["scores"].values()), r["total"])
            for k, (lo, hi) in r.get("bounds", {}).items():
                s = r["scores"]
                value = s[k] if k in s else s["miss"]+s["version"]
                require(lo-1e-10 <= value <= hi+1e-10, "Printing interval")
    for lag, key in enumerate(("price", "lag_price")):
        r = v["full"][key]
        require(r["n"] == 34-lag and r["matched"] == 28-lag, "Observed months")
        close(r["total"], empirical[lag])
        close(r["total"], r["missing"] + r["group"] + sum(r["scores"].values()))
        extra = v["extras"][key]
        for item in PIECES:
            close(sum(extra["split"][item].values()), v["panels"]["all"][key]["scores"][item])
        physical = v["panels"]["adjacent"][key]
        close(physical["total"], v["panels"]["same_dates"][key]["total"])
        for k, (lo, hi) in extra["precision"].items():
            require(lo <= physical["scores"][k] <= hi, "Level bounds")
        for tag, name in (("all_net", "all"), ("pair_net", "adjacent")):
            z = extra[tag]
            close(z["shared"] + z["net"], v["panels"][name][key]["total"])
            close(z["net"], sum(z["scores"].values()))
    for name, rows_ in v["timing"].items():
        for k, value in v["panels"][name]["price"]["scores"].items():
            close(value, sum(row[k] for row in rows_.values()))
    for name in ("all", "aligned"):
        s = v["previous_miss"][name]
        close(s["plan_change"] - 1, s["next_plan_growth"])
        close(s["next_actual_growth"], s["next_plan_growth"] + s["next_miss"])
    return v


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.out, "Both local directories required")
        records, pairs = panel(args.base)
        common = list(max(records, key=len))
        tables = {"monthly.csv": [{k: r.get(k) for k in common} for r in records],
                  "adjacent.csv": pairs}
        report = finish(private_directory(args.out), validate(study(records, pairs)), tables)
        if args.publish:
            write_json(OUT, report)
        elif OUT.exists():
            require(report["local_sha256"] == read(OUT)["local_sha256"], "Local output changed")
    else:
        require(not args.publish, "No local data")
        report = validate(read(OUT))
    print("Monthly decomposition" if args.out else "Published arithmetic only",
          [x["total"] for x in report["full"].values()])


if __name__ == "__main__":
    main()
