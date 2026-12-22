"""Section 142. Winter calendar, pre-month output notices, price netting and matched tests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import winter_output_sources as src
from . import winter_output_geometry as geo
from .record import (VERIFY, check_hashes, close, finish, fingerprints, mapped, private_directory, read,
                     require, write_json)

ms, pv = geo.ms, src.pv
OUT = VERIFY/"lc_evidence_winter_output_20261223.json"
FILES = list(dict.fromkeys([*ms.FILES, ms.OUT, *pv.FILES, pv.OUT, Path(src.__file__).resolve(),
                            Path(geo.__file__).resolve(), Path(__file__).resolve()]))
FLOWS = ["monthly", "intensity"]
PLAN = dict(levels=src.LEVELS, winter=src.WINTER, routes=src.ROUTES, recovery="March vs Jan + Feb daily",
            clocks=list(range(1, 11)), cases=ms.mix.CASES, innovations=ms.mix.SHOCKS,
            components=["sc", "mica", "salt", "calendar"],
            price_legs=["previous_10_to_last", "last_to_first", "first_to_current_10", "deflator"],
            contrasts=list(geo.DESIGNS), tonnes_half_width=src.HALF_T, pp_half_width=src.HALF_PP,
            guard=geo.GUARD, tolerance=geo.TOL, holidays=src.DATES,
            scope="Exploratory after section 138. No causal or population test. No replacement of actual "
                  "observations by plans. Only contemporaneous demand, first-order, independent arrivals, "
                  "each variance constant over origin dates. 2023 uses February and March only.")
N, JFM = geo.N, src.JFM
REST = np.setdiff1d(np.arange(N), JFM)
LOCAL = ["calendar.csv", "releases.csv", "quotes.csv", "routes.csv", "columns.csv"]


def center(a):
    return a-a.mean(axis=0)


def log_components(q):
    """Log-mean weights on daily output. Equal aggregate levels allow offsetting route shifts."""
    require(q.ndim == 2 and (q > 0).all(), "Positive output levels")
    total = q.sum(1)
    x = np.diff(total)/total[:-1]
    scale = np.divide(np.log1p(x), x, out=np.ones_like(x), where=x != 0)/total[:-1]
    v = np.diff(q, axis=0)*scale[:, None]
    close(max(abs(v.sum(1)-np.diff(np.log(total)))), 0., 1.e-12)
    return v


def components(tab, data):
    require(all(tab[t]["report"] == "TH2603" and tab[t]["report_date"] == "2026-03-12"
                for t in src.LEVELS), "Only one later route panel")
    q = src.tonnes(tab, src.LEVELS)
    length = np.array([src.days(t) for t in src.LEVELS])
    x = log_components(q/length[:, None])
    d = np.diff(np.log(length))
    close(max(abs(d-data["d"][:N])), 0., 1.e-12)
    close(max(abs(data["q"][:N]-x.sum(1)-d)), 0., 1.e-12)
    arrays = dict(monthly=np.column_stack([x, d]), intensity=x)
    table = [dict(month=m, **dict(zip(PLAN["components"], u)))
             for m, u in zip(src.LEVELS[1:], arrays["monthly"])]
    return arrays, q.sum(1), table


def split(a):
    """Full centered sums, plus an orthogonal within-quarter/within-rest/between split."""
    x = center(a)
    w = np.zeros_like(x)
    r = np.zeros_like(x)
    w[JFM], r[REST] = center(x[JFM]), center(x[REST])
    return dict(full=x, winter=x[JFM], other=x[REST], within=w, rest=r, between=x-w-r)


def partitions(flow, legs):
    """Every contribution uses the same full 11-change normalization."""
    f, h = split(flow), split(legs)
    sp = np.linalg.norm(h["full"].sum(1))
    sq = np.linalg.norm(f["full"].sum(1))
    out = {}
    for key in f:
        q = f[key].sum(1)/sq
        p = h[key].sum(1)/sp
        out[key] = dict(qq=float(q@q), pp=float(p@p), pq=float(p@q),
                        quantity_terms=(q@f[key]/sq).tolist(), cross_terms=(p@f[key]/sq).tolist(),
                        price_terms=(q@h[key]/sp).tolist())
    return out


def offsets(legs):
    """Absolute movement offset inside fixed tenth-to-tenth intervals, nominal legs only."""
    ans = {}
    for name, i in [("winter", JFM), ("other", REST)]:
        a = legs[i, :3]
        opposite = a[:, 0]*a[:, 2] < 0.
        ans[name] = dict(offset=float(1-abs(a.sum(1)).sum()/abs(a).sum()),
                         opposed=int(np.sum(opposite)), n=len(i))
        if name == "winter":
            ans[name]["opposed_months"] = [src.WINTER[j] for j in np.flatnonzero(opposite)]
    return ans


def clocks(data, levels):
    """Count directional matches, avoiding proprietary price paths and overlapping-day inference."""
    p = data["p"][:N]
    cpi = ms.br.tp.tc.ec.rates.cpi()
    d = np.diff(np.log([cpi[t][0] for t in src.LEVELS]))
    counts = {}
    # Verify the sign of the 3-line change even with coherent printing uncertainty.
    eps = 3*src.HALF_T
    low = np.log((levels[1:]-eps)/(levels[:-1]+eps))
    high = np.log((levels[1:]+eps)/(levels[:-1]-eps))
    for measure, p0 in [("real", p), ("nominal", p+d[:, None])]:
        pp = center(p0[JFM])
        require(abs(p0[JFM]).min() > 1.e-8, "Ambiguous sign")
        record = dict(within_pp=(np.sum(pp**2, axis=0)/np.sum(center(p0)**2, axis=0)).tolist())
        for flow in FLOWS:
            correction = data["d"][:N] if flow == "intensity" else np.zeros(N)
            q = (data["q"][:N]-correction)[JFM]
            require(np.all(((low-correction)[JFM]*q > 0.) & ((high-correction)[JFM]*q > 0.)),
                    "Uncertain production direction")
            align = p0[JFM]*q[:, None] > 0
            record[flow] = dict(by_month=align.sum(1).tolist(), by_session=align.sum(0).tolist(),
                                positive_within=int(np.sum(center(q)@pp > 0.)))
        counts[measure] = record
    return counts


def premonth(releases, flow):
    """No fitted coefficient, no pooled moving base; each target is kept separate."""
    require([r["month"] for r in releases] == src.WINTER, "Three releases")
    def series(k):
        return np.array([r[k] for r in releases])
    d = series("calendar") if flow == "intensity" else np.zeros(3)
    q = series("routes")-d
    terms = np.stack([series(k) for k in ("early", "late", "release", "later", "routes")])
    parts = np.vstack([terms[0]-d, np.diff(terms, axis=0)])
    close(max(abs(parts.sum(0)-q)), 0., 1.e-12)
    a = center(q)
    out = dict(cross=(parts@a/(a@a)).tolist(), comparison={})
    for k in ["early", "late"]:
        f = series(k)-d
        row = {}
        for tag in ["release", "later", "routes"]:
            y = series(tag)-d
            residual = y-f
            row[tag] = dict(signs=int(np.sum(y*f > 0)),
                            rms_log=float(np.sqrt(np.mean(residual**2))),
                            relative_ss=float((residual@residual)/(y@y)),
                            within_ss=float((center(residual)@center(residual))/(center(y)@center(y))))
        out["comparison"][k] = row
    return out


def check_partition(block, reference, flow):
    require(list(block) == ["full", "winter", "other", "within", "rest", "between"], "Scope")
    for row in block.values():
        require(len(row["price_terms"]) == 4 and len(row["quantity_terms"]) ==
                len(row["cross_terms"]) == (4 if flow == "monthly" else 3) and
                min(row["pp"], row["qq"]) >= 0 and row["qq"]*row["pp"] >= row["pq"]**2-1e-12,
                "Moment dimensions")
        for x, y in [("quantity_terms", "qq"), ("cross_terms", "pq"), ("price_terms", "pq")]:
            close(sum(row[x]), row[y], 1.e-11)
    for key, value in block["full"].items():
        for tags in [("winter", "other"), ("within", "rest", "between")]:
            total = sum(np.array(block[t][key]) for t in tags)
            close(np.max(abs(np.asarray(value)-total)), 0., 1.e-11)
    close(block["full"]["pp"], 1., 1.e-11)
    close(block["full"]["qq"], 1., 1.e-11)
    close(block["full"]["pq"], reference["pq"], 1.e-11)


def check_geometry(records, parent, matrices=None):
    """Without source files only the untransformed 357 model columns are public."""
    require(list(records) == list(geo.DESIGNS), "Contrasts")
    for key, rows in records.items():
        s = rows["certificate"]
        require(len(s["min_slack"]) == len(PLAN["cases"]) and
                min(s["min_slack"]) >= geo.GUARD*.99 and 0 < s["weight"] < 1 and
                s["cap"] > 0 and s["slope"] > 0, "Support bound")
        if matrices is not None or key == "whole":
            mat = matrices[key][:, :2] if matrices is not None else geo.historical()
            cert = geo.certificate(mat)
            for field in ["cap", "slope", "min_slack", "weight"]:
                close(np.max(abs(np.asarray(s[field])-cert[field])), 0., 1.e-10)
            # Multiple nearly identical supporting rows can tie under rounding.
            a, b = mat[s["rows"]]
            w = s["weight"]
            close(w*a[1]+(1-w)*b[1], 0., 1.e-10)
            close(w*a[0]+(1-w)*b[0], s["cap"]-geo.GUARD, 1.e-10)
        require([a["session"] for a in rows["price_clocks"]] == PLAN["clocks"], "Sessions")
        for item in rows["price_clocks"]:
            def check_gap(a):
                h, c = a["Hq"], a["rho"]
                require(h > 0 and abs(c) <= 1., "Observable pair")
                close(a["gap"], h*h+s["slope"]*h*c-s["cap"], 1.e-10)
            for flow in FLOWS:
                row = item[flow]
                check_gap(row)
                require(("proof" in row) == (row["gap"] <= geo.TOL), "Missing follow-up")
                if "proof" in row:
                    proof = row["proof"]
                    require(list(proof) == PLAN["cases"], "Per-design witness")
                    for checks in proof.values():
                        require(list(checks)[:2] == ["price_output", "plus_routes"], "Nested check")
                        for value in (checks["price_output"], checks["plus_routes"]):
                            require(("separator" in value) != ("w" in value), "Single witness type")
                        if "w" in checks["price_output"]:
                            u = checks["upper_relative"]["squared"]
                            require(u > 0., "Conditional maximum")
                            if u+geo.TOL < item["Hr"]**2:
                                require("separator" in checks["plus_routes"], "Unexpected witness")
                        else:
                            require("separator" in checks["plus_routes"], "Constraint nesting")
                    if matrices is not None:
                        geo.exact(matrices[key], [row["Hq"]**2, row["rho"]*row["Hq"],
                                                  item["Hr"]**2], proof)
                if key == "whole":
                    prior = parent["windows"]["short"][flow]["whole"][item["session"]-1]
                    for k, z in [("Hq", "Hq"), ("rho", "pq")]:
                        close(row[k], prior[z], 1.e-10)
                    close(item["Hr"], prior["Hr"], 1.e-10)
            if key == "whole":
                a = item["holiday"]
                check_gap(a)
                check_gap(a["full_break"])
                require(len(a["equivalent_days"]) == 2 and
                        all(-1.e-12 <= d <= 4.+1.e-12 for d in a["equivalent_days"]) and
                        a["lower_rounded"] <= a["gap"] <=
                        min(a["full_break"]["gap"], item["intensity"]["gap"])+geo.TOL,
                        "Holiday minimization order")


def validate(v, matrices=None):
    check_hashes(v, FILES)
    parent = ms.validate(read(ms.OUT))
    versions = pv.validate(read(pv.OUT))
    require(v["plan"] == PLAN and list(v["sources"]) == list(src.SOURCES), "Winter scope")
    for key, (issue, locator, sha) in src.SOURCES.items():
        row = v["sources"][key]
        receipt = {k: r for k, r in row.items() if k not in ["posted", "locator", "receipt_sha256"]}
        encoded = (json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf8")
        require(sha256(encoded).hexdigest() == sha, "Altered receipt")
        require((row["posted"], row["locator"], row["receipt_sha256"]) == (issue, locator, sha) and
                row["url"].startswith("https://") and len(row["sha256"]) == 64, "Receipts")
    for year in src.DATES:
        w = v["seasons"][year]
        require(w["holidays"] == src.holiday_counts(year) and
                list(w["direction"]) == ([year+"-03"] if year == "2023" else
                                          [year+f"-{m:02}" for m in (1, 2, 3)]), "No source splice")
        require((w["march"] is None) == (year == "2023"), "First year coverage")
        if w["march"] is not None:
            close(sum(w["march"]["shares"]), 1., 1.e-12)
    require([r["month"] for r in v["clock"]] == src.WINTER, "Release scope")
    public = {"103116107": -9., "103115672": -9., "103156523": 1., "103156212": -5., "103202896": 25.}
    for row, p, initial in zip(v["clock"], versions["clock"][-3:], [-10., 2., 23.]):
        close(row["early_pct"], public[row["notices"][0]], 1.e-12)
        close(row["late_pct"], public[row["notices"][-1]], 1.e-12)
        close(row["release_pct"], initial, 1.e-12)
        require(row["early_at"] == p["first_at"] <= row["late_at"] and
                row["late_at"][:7] < row["month"] and row["quote"] < row["release"][:10] and
                row["release"] == p["initial_at"], "Look-ahead guard")
        for tag in ["early", "late", "release"]:
            ratio = src.days(row["before"][:7])/src.days(row["month"])
            close(1.+row[tag+"_daily_pct"]/100., (1.+row[tag+"_pct"]/100.)*ratio, 1.e-12)
    for flow in FLOWS:
        check_partition(v["parts"][flow], parent["windows"]["short"][flow]["whole"][-1], flow)
        b = v["forecasts"][flow]
        close(sum(b["cross"]), 1., 1.e-11)
        for pred in b["comparison"].values():
            for item in pred.values():
                require(0 <= item["signs"] <= 3 and min(item[k] for k in
                        ("relative_ss", "within_ss", "rms_log")) >= 0., "Forecast comparison")
    for k, n in [("winter", 3), ("other", 8)]:
        a = v["offsets"][k]
        require(a["n"] == n and 0 <= a["opposed"] <= n and 0 <= a["offset"] <= 1, "Quote legs")
    for measure in ["real", "nominal"]:
        b = v["clocks"][measure]
        require(len(b["within_pp"]) == 10 and all(0 <= p <= 1 for p in b["within_pp"]), "Price shares")
        for flow in FLOWS:
            s = b[flow]
            require(len(s["by_month"]) == 3 and len(s["by_session"]) == 10 and
                    all(0 <= n <= 10 for n in s["by_month"]) and all(0 <= n <= 3 for n in s["by_session"]) and
                    sum(s["by_month"]) == sum(s["by_session"]), "Matched signs")
    close(v["parts"]["monthly"]["within"]["pp"], v["clocks"]["real"]["within_pp"][-1], 1.e-10)
    check_geometry(v["geometry"], parent, matrices)
    if "local_sha256" in v:
        require(list(v["local_sha256"]) == LOCAL and all(len(z) == 64 for z in v["local_sha256"].values()),
                "Archive manifest")
    return v


def run(base, source, originals, out):
    private_directory(out)
    sources = src.sources(originals)
    data = ms.observed(base)
    tab = mapped(ms.br.tp.tc.costs.panel(base), "month")
    seasons, raw = src.seasons(tab)
    arrays, levels, routes = components(tab, data)
    clock, releases = src.forecasts(base, tab)
    close(max(abs(pv.vector(releases, "routes")-data["q"][JFM])), 0., 1.e-11)
    legs, quotes = src.quotes(base, tab, data["p"][:N, -1], clock)
    mats = geo.columns(source)
    geo_data, proofs = geo.study(read(ms.OUT), data, levels, mats)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), sources=sources, seasons=seasons,
                  clock=clock, clocks=clocks(data, levels), offsets=offsets(legs), geometry=geo_data,
                  parts={k: partitions(v, legs) for k, v in arrays.items()},
                  forecasts={k: premonth(releases, k) for k in FLOWS})
    archive = dict(zip(LOCAL, [raw, releases, quotes, routes, proofs]))
    return finish(out, validate(result, mats), archive)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "source", "originals", "out"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.out:
        require(args.base and args.source and args.originals, "Missing archives")
        result = run(args.base, args.source, args.originals, args.out)
        if args.publish:
            write_json(OUT, result)
        elif OUT.exists():
            require(result == read(OUT), "Private replay differs")
        print("Local data, article receipts and all projected columns checked.")
    else:
        require(not args.publish and not args.base and not args.originals, "Use --out to recompute")
        result = validate(read(OUT), geo.columns(args.source) if args.source else None)
        print("Summary and response archive checked." if args.source else
              "Portable aggregates and original model bound only. No private input replay.")
    winter = result["parts"]["monthly"]["winter"]
    print("Q1 shares", winter["qq"], winter["pp"], "min holiday lower bound",
          min(x["holiday"]["lower_rounded"] for x in result["geometry"]["whole"]["price_clocks"]))


if __name__ == "__main__":
    main()
