"""Compare dated public LC forecasts without treating different sources as plant revisions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

from . import schedule_clock as sc, schedule_split as prior
from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, finish, fingerprints,
                     mapped, measurement, months, private_directory, read, require, rows, write_json)

NAME = "lc_evidence_plan_vintages_20261220.json"
REF, OUT = ROOT/"references"/NAME, VERIFY/NAME
co = sc.cross
FILES = [Path(__file__).resolve(), REF, prior.OUT, co.OUT, co.REF, co.SPEC, co.ac.REF, co.ac.SCOPE,
         sc.smm.OUT, sc.smm.SPEC, sc.smm.PHASE1, doc("measurement"),
         *[Path(m.__file__) for m in (co, co.ac, co.time, sc, sc.smm)]]
SPECIAL = ("2024-06", "2025-01", "2025-02", "2025-03")
ROLES = ("first", "report", "last")
ORDER = ("early", "other")
TIMES = co.time.LABELS


def evidence(home):
    from bs4 import BeautifulSoup

    texts, dates = {}, {}
    for r in read(REF)["files"]:
        p = home/r["file"]
        require(digest(p) == r["sha256"], "Source snapshot "+r["id"])
        page = BeautifulSoup(p.read_bytes(), "lxml", from_encoding="utf8")
        item, = [row for row in json.loads(page.find("script", type="application/ld+json").string)["@graph"]
                 if row.get("@type") == "NewsArticle"]
        require(item["datePublished"] == r["published"] == r["modified"] == item["dateModified"],
                "Stated publication date")
        stamp = datetime.fromisoformat(r["published"])
        text = page.get_text(" ", strip=True)
        t = stamp.strftime("%Y-%m-%d %H:%M")
        require(stamp.strftime("%z") == "+0800" and t in text and
                page.title.get_text(strip=True) == r["title"], "Visible article date")
        if r["checked"] == "public_headline_only":
            require("登录后查看全文" in text, "Restricted source")
            body = r["title"]
        else:
            require("登录后查看全文" not in text, "Unverified article")
            body = "\n".join(a.get_text(strip=True) for a in page.find_all("p"))
        texts[r["id"]], dates[r["id"]] = body, t
    return texts, dates


def public_values(texts, dates):
    def number(key, rx):
        hits = re.findall(rx, texts[key])
        require(len(hits) == 1, "Check release "+key)
        return float(hits[0])
    events = []

    def add(m, key, x, y=None, approx=False):
        events.append(dict(month=m, issue=dates[key], code=key, lo=x, hi=x if y is None else y,
                           approx=approx))

    for k in ("june2406", "102792980"):
        add("2024-06", k, number(k, r"预期6月环增([0-9.]+)%至6\.49万吨"))
    for k in ("103116107", "103115672"):
        add("2025-01", k, -number(k, r"预计2025年1月国内碳酸锂总产量将环比减少([0-9.]+)%"))
    (a, b), = re.findall(r"预计1月国内碳酸锂产出量环比减少([0-9.]+)%-([0-9.]+)%", texts["103123204"])
    add("2025-01", "103123204", -float(b), -float(a))
    add("2025-02", "103156523", number("103156523", r"预计2月SMM国内碳酸锂总产量将有上行趋势，预计环比增加([0-9.]+)%左右"), approx=True)
    add("2025-02", "103156212", -number("103156212", r"预计2月SMM国内碳酸锂总产量仍持续下行，预计环比减少([0-9.]+)%"))
    for k in ("103202896", "103199722"):
        add("2025-03", k, number(k, r"预计3月SMM国内碳酸锂总产量将显著上行，预计环比增加([0-9.]+)%"))
    actual = {}
    for m, keys, expr, sign in [
        ("2025-01", ["103156523", "103156212"], r"2025年1月SMM国内碳酸锂总产出呈下行趋势，环比减少([0-9.]+)%", -1),
        ("2025-02", ["103202896", "103199722"], r"2025年2月SMM国内碳酸锂总产量逐步恢复，环比增加([0-9.]+)%", 1),
        ("2025-03", ["103255856", "103253731"], r"2025年3月(?:SMM碳酸锂总产量|国内碳酸锂总产量创下新高，)环比增加([0-9.]+)%", 1),
    ]:
        values = [sign*number(k, expr) for k in keys]
        close(*values)
        require(dates[keys[0]] < dates[keys[-1]], "Check first report order")
        actual[m] = (dates[keys[0]], dates[keys[-1]], values[0])
    return events, actual


def chronology(views, release):
    ordered = sorted(views, key=lambda r: r["issue"])
    require(len({r["issue"] for r in views}) == len(views) and
            len({r["month"] for r in views}) == 1, "Distinct dates for one target")
    m = ordered[0]["month"]
    for r in ordered:
        require(-100 < r["lo"] <= r["hi"] and r["issue"][:7] in (sc.lag_month(m), m)
                and r["issue"] < release, "Subsequent outcome or mismatched forecast")
    return ordered[0], ordered[-1]


def mid(r):
    return np.log1p((r["lo"]+r["hi"])/200)


def market(base):
    lab = base/"生产决策_20261220"
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    root = lab/"产量预期"
    history = rows(root/"核算/clock.csv", read(sc.smm.OUT)["local_sha256"]["clock.csv"])
    fresh = sc.smm.archive(base, root/"原件")
    require([r["month"] for r in history] == [r["month"] for r in fresh] ==
            months("2022-11", "2025-09"), "Original window")
    daily = {}
    for q in measurement(home, "daily_local.csv", "计算结果"):
        if q["P"]:
            daily.setdefault(q["date"][:7], []).append((q["date"], float(q["P"])))
    steel = mapped(co.archived(lab/"Mysteel"), "month")
    assoc = mapped(co.ac.records(lab), "month")
    return history, fresh, daily, steel, assoc


def inputs(base, home):
    events, actual = public_values(*evidence(home))
    history, fresh, daily, steel, assoc = market(base)
    sample, shared, log = [], [], []
    for i, (r, a) in enumerate(zip(history, fresh, strict=True)):
        if not i or not r["low"]:
            continue
        m = r["month"]
        require(all(a[k] == r[k] for k in ("sha256", "reported", "release", "actual_sha256")),
                "Original release")
        for k in ("actual_pct", "low", "high"):
            close(a[k], float(r[k]))
        report = dict(month=m, issue=r["reported"], code="monthly", lo=a["low"], hi=a["high"], approx=False)
        at = r["release"]
        if m in actual:
            at, recorded, value = actual[m]
            require(recorded == r["release"], "Release alias")
            close(value, a["actual_pct"])
        views = [t for t in events if t["month"] == m]
        duplicate = [t for t in views if t["issue"] == r["reported"]]
        if duplicate:
            require(len(duplicate) == 1 and all(duplicate[0][k] == report[k] for k in ("lo", "hi")),
                    "Article alias")
        else:
            views.append(report)
        first, last = chronology(views, at)
        log.extend(views)
        pre_views = [z for z in views if z["issue"][:7] < m]
        benchmark = max(pre_views, key=lambda z: z["issue"]) if pre_views else first
        d = dict(month=m, price=float(r["real"]), lag_price=float(history[i-1]["real"]),
                 book=float(r["book"]), initial=np.log1p(a["actual_pct"]/100),
                 initial_at=at, report_at=report["issue"], first_at=first["issue"], last_at=last["issue"],
                 pre_lo=benchmark["lo"], pre_hi=benchmark["hi"],
                 approx=first["approx"], count=len(views), f_lo=np.log1p(min(t["lo"] for t in views)/100),
                 f_hi=np.log1p(max(t["hi"] for t in views)/100))
        for label, v in zip(ROLES, (first, report, last), strict=True):
            d[label] = mid(v)
            legs = co.time.endpoints(daily[sc.lag_month(m)], daily[m], v["issue"][:10], float(r["deflator"]))
            close(legs.sum(), d["price"])
            d.update({label+"_"+p: val for p, val in zip(TIMES, legs, strict=True)})
        sample.append(d)
        if m in steel:
            t = steel[m]
            u, b = t["plan_reported"], float(t["prior_t"])
            require(first["issue"] != u and max(u, first["issue"]) < min(at, t["reported"]), "Target after both")
            plan = np.log(float(t["planned_t"])/b)
            smm_first = first["issue"] < u
            f, g = (d["first"], plan) if smm_first else (plan, d["first"])
            shared.append(dict(**d, steel=plan, steel_at=u, early=f, other=g, smm_first=smm_first,
                               expanded=bool(t["old_t"]), source=t["plan_url"],
                               survey=np.log(float(t["actual_t"])/b),
                               original=np.log(float(t["old_t"] or t["actual_t"])/b),
                               association=np.log1p(assoc[m]["pct"]/100)))
    require([d["month"] for d in sample] == months("2022-12", "2025-03") and
            [d["month"] for d in shared] == months("2024-05", "2025-03"), "Matched windows")
    return sample, shared, log


def vector(panel, k):
    return np.array([r[k] for r in panel], float)


def weights(panel, price="price"):
    x, q = [co.ac.centered(vector(panel, key)) for key in (price, "book")]
    denom = np.linalg.norm(x)*np.linalg.norm(q)
    require(denom > 0, "Common denominator")
    return x/denom


def split(panel, price, order):
    w = weights(panel, price)
    head, tail = [vector(panel, k) for k in order]
    y, q = [vector(panel, k) for k in ("initial", "book")]
    result = dict(total=float(w@q), start=float(w@head), change=float(w@(tail-head)),
                  after=float(w@(y-tail)), version=float(w@(q-y)))
    close(result["total"], co.ac.coef(vector(panel, price), q))
    close(result["total"], sum(result[k] for k in ("start", "change", "after", "version")))
    return result


def errors(panel, names, targets):
    def ordinary(k):
        return 100*np.expm1(vector(panel, k))
    return {target: {k: float(abs(ordinary(target)-ordinary(k)).mean()) for k in names}
            for target in targets}


def price_legs(panel, label):
    z = np.column_stack([vector(panel, label+"_"+p) for p in TIMES])
    x, q = [co.ac.centered(vector(panel, key)) for key in ("price", "book")]
    forecast = co.ac.centered(vector(panel, label))
    scores = z.T @ forecast / (np.linalg.norm(x)*np.linalg.norm(q))
    close(sum(scores), weights(panel)@forecast)
    return dict(zip(TIMES, scores.tolist(), strict=True))


def threshold(w, lo, hi, missing):
    """Fixed weights. How much must at least one unobserved pre-month rate differ?"""
    require(w.shape == lo.shape == hi.shape == missing.shape and np.all(lo <= hi) and
            missing.any() and np.all(lo > -100), "Allowable rates")

    def lowest(pp):
        floor = np.where(w >= 0, lo, hi)-np.sign(w)*missing*pp
        require(np.all(floor > -100), "Growth domain")
        return float(w@np.log1p(floor/100))

    if lowest(0) <= 0:
        return 0.
    high = float(np.min(100+lo[missing]))*.99
    require(lowest(high) < 0, "No bracket")
    left = 0.
    for _ in range(60):
        mid = (left+high)/2
        if lowest(mid) > 0:
            left = mid
        else:
            high = mid
    close(lowest(high), 0, 1e-10)
    return high


def before_bound(panel, price):
    w = weights(panel, price)
    low, high = (vector(panel, k) for k in ("pre_lo", "pre_hi"))
    fixed = (low+high)/2
    missing = np.array([r["first_at"][:7] == r["month"] for r in panel], bool)
    return dict(missing=int(missing.sum()), anchor=float(w@np.log1p(fixed/100)),
                point=threshold(w, fixed, fixed, missing),
                interval=threshold(w, low, high, missing))


def joint_bound(w, lo, hi, missing):
    """Smallest common tolerance allowing both standardized cross-products to be nonpositive."""
    from scipy.optimize import linprog

    require(w.shape == (2, len(lo)) and lo.shape == hi.shape == missing.shape and
            np.all(lo <= hi) and np.all(lo > -100) and missing.any(), "Joint domain")
    diff = w[0] - w[1]
    crossings = -w[1, diff != 0] / diff[diff != 0]
    grid = np.unique(np.r_[0., crossings[(0 < crossings) & (crossings < 1)], 1.])
    combined = grid[:, None]*w[0]+(1-grid[:, None])*w[1]

    def box(pp):
        return np.log1p((lo-pp*missing)/100), np.log1p((hi+pp*missing)/100)

    def dual(pp):
        lower, upper = box(pp)
        return np.minimum(combined*lower, combined*upper).sum(axis=1)

    left, right = 0., float(np.min(100+lo[missing]))*.99
    require(np.max(dual(right)) <= 0, "Joint bracket")
    for _ in range(60):
        mid = (left+right)/2
        if np.max(dual(mid)) > 0:
            left = mid
        else:
            right = mid
    lower, upper = box(right)
    n = len(lo)
    sol = linprog(np.r_[np.zeros(n), 1.], A_ub=np.column_stack([w, -np.ones(2)]),
                  b_ub=np.zeros(2), bounds=list(zip(lower, upper, strict=True))+[(None, None)],
                  method="highs")
    require(sol.success and np.max(w@sol.x[:-1]) <= 1e-8, "Feasible point")
    objective = dual(right)
    close(sol.fun, float(objective.max()), 1e-8)
    require(right < 1e-9 or np.max(dual(right-1e-6)) > 0, "Tighter box")
    return dict(pp=right, weight=float(grid[objective.argmax()]),
                dual_gap=abs(float(objective.max()-sol.fun)))


def both_prices(panel):
    w = np.stack([weights(panel, key) for key in ("price", "lag_price")])
    lo, hi = (vector(panel, k) for k in ("pre_lo", "pre_hi"))
    center = (lo+hi)/2
    missing = np.array([r["first_at"][:7] == r["month"] for r in panel], bool)
    return dict(point=joint_bound(w, center, center, missing), interval=joint_bound(w, lo, hi, missing))


def study(panel, both=False):
    names = (*ROLES, "steel", *ORDER) if both else ROLES
    targets = ("book", "initial", "survey", "original", "association") if both else ("book", "initial")
    results = dict(n=len(panel), mae=errors(panel, names, targets))
    for xkey in ("price", "lag_price"):
        w = weights(panel, xkey)
        k0, k1 = ORDER if both else ("first", "last")
        box_lo, box_hi = (vector(panel, k) for k in ("f_lo", "f_hi"))
        if both:
            box_lo = np.minimum(box_lo, vector(panel, "steel"))
            box_hi = np.maximum(box_hi, vector(panel, "steel"))
        partials = [split(panel[:i]+panel[i+1:], xkey, (k0, k1)) for i in range(len(panel))]
        results[xkey] = dict(decomposition=split(panel, xkey, (k0, k1)),
                             plan_scores={k: float(w@vector(panel, k)) for k in names},
                             envelope=sc.smm.linear_range(w, box_lo, box_hi),
                             leave={k: [min(t[k] for t in partials), max(t[k] for t in partials)]
                                    for k in ("start", "change", "total")})
    if not both:
        results["timing"] = {k: price_legs(panel, k) for k in ROLES}
    else:
        results["smm_first"] = sum(r["smm_first"] for r in panel)
    return results


def calculate(panel, shared):
    require([r["month"] for r in panel if r["count"] > 1] == list(SPECIAL), "Repeated dates")
    public_clock = [{k: r[k] for k in ("month", "initial_at", "first_at", "last_at", "report_at",
                                       "count", "approx")} for r in panel]
    same = study(panel)
    extra = [r for r in panel if not r["approx"] and r["month"] != "2024-06"]
    alternatives = [r for r in shared if not r["expanded"]]
    both = study(shared, True)
    support = {r["month"]: r["steel"] for r in shared}
    bounds = {}
    for k in ("price", "lag_price"):
        w = weights(panel, k)
        forecast = np.array([support.get(r["month"], r["first"]) for r in panel])
        lo, hi = vector(panel, "f_lo"), vector(panel, "f_hi")
        v = before_bound(panel, k)
        omit = [before_bound(panel[:i]+panel[i+1:], k)["point"] for i in range(len(panel))]
        bounds[k] = dict(**v, leave=[min(omit), max(omit)],
                         both=sc.smm.linear_range(w, np.minimum(lo, forecast), np.maximum(hi, forecast)))
    return dict(sha256_lf=fingerprints(FILES), clock=public_clock, same=same,
                unambiguous=study(extra), shared=both, unchanged=study(alternatives, True),
                monthly_only=study([r for r in shared if r["first_at"][:7] == r["month"]], True),
                pre_bounds=bounds, joint=both_prices(panel))


def validate(v):
    check_hashes(v, FILES)
    clock = v["clock"]
    require([r["month"] for r in clock] == months("2022-12", "2025-03") and
            [r["month"] for r in clock if r["first_at"][:7] < r["month"]] ==
            months("2025-01", "2025-03"), "Timing")
    require(all(r["first_at"] <= r["report_at"] <= r["last_at"] < r["initial_at"] for r in clock),
            "Report versions")
    prior_stats = read(prior.OUT)["panels"]["all"]
    for name, n in (("same", 28), ("unambiguous", 26), ("shared", 11), ("unchanged", 8), ("monthly_only", 8)):
        case = v[name]
        require(case["n"] == n, "Support")
        pair = ORDER if "smm_first" in case else ("first", "last")
        for key in ("price", "lag_price"):
            rec = case[key]
            d, scores = rec["decomposition"], rec["plan_scores"]
            close(d["start"], scores[pair[0]])
            close(d["start"]+d["change"], scores[pair[1]])
            close(sum(d[k] for k in ("start", "change", "after", "version")), d["total"])
            low, high = rec["envelope"]
            require(all(low-1e-10 <= z <= high+1e-10 for z in scores.values()), "Rate bounds")
            if name == "same":
                close(d["total"], prior_stats[key]["total"])
                close(scores["report"], prior_stats[key]["scores"]["plan"])
                b = v["pre_bounds"][key]
                require(b["missing"] == 25 and 0 <= b["interval"] <= b["point"]+1e-10 and
                        b["both"][0] <= low+1e-10 and b["both"][1] >= high-1e-10, "Sensitivity")
        for tag, legs in case.get("timing", {}).items():
            close(sum(legs.values()), case["price"]["plan_scores"][tag])
    for tag in ("point", "interval"):
        j = v["joint"][tag]
        require(0 <= j["weight"] <= 1 and j["dual_gap"] < 1e-8 and
                j["pp"]+1e-8 >= max(b[tag] for b in v["pre_bounds"].values()), "Joint threshold")
    require(v["joint"]["interval"]["pp"] <= v["joint"]["point"]["pp"]+1e-8, "Interval relaxation")
    return v


def run(base, out):
    data, joint, articles = inputs(base, base/"排产时点_20261220/预告版本/原件")
    v = validate(calculate(data, joint))
    return finish(private_directory(out), v, {"same.csv": data, "joint.csv": joint, "versions.csv": articles})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.out, "Both paths needed")
        v = run(args.base, args.out)
        if args.publish:
            write_json(OUT, v)
        elif OUT.exists():
            require(v["local_sha256"] == read(OUT)["local_sha256"], "Local files differ")
    else:
        require(not args.publish, "No local inputs")
        v = validate(read(OUT))
    print("Source replay" if args.out else "Aggregate checks only", v["same"]["price"]["decomposition"])


if __name__ == "__main__":
    main()
