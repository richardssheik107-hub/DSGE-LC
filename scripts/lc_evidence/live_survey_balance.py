"""#446. Retrospective survey stock, production and the residual factory flow."""
import argparse
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/"references/lc_evidence_live_survey_balance_20261225.json"
require(digest(DOC, True) == "55d1eec05bde5137160b20957db9e319631a92544867413d56d078471f88c163",
        "Registered design changed")
P = read(DOC)
OUT = VERIFY/DOC.name
INDEX = ROOT/"references/lc_evidence_cross_outlook_20261220.json"
CERT = {k: VERIFY/f"lc_evidence_{k}_20261225.json" for k in P["certificates"]}
FILES = [DOC, INDEX, *CERT.values(), Path(__file__).resolve(), ROOT/"tests/test_lc_live_survey_balance.py"]
DATES = months(*P["dates"])
BASE = P["routes"]
GROUPS = tuple(P["counts"])
MAIN = GROUPS[:4]
FIELDS = ("q0", "q1", "i0", "i1", "x", "g", "u", "v", "cover0", "cover1",
          "d_cover", "dlog_q", "dlog_i", "dlog_cover")
STATS = ("stock_slope", "residual_slope", "stock_corr", "residual_corr", "stock_relative_sd",
         "cover_mean", "cover_change", "cover_slope", "scale_slope", "cover_corr",
         "log_cover_sd", "log_cover_corr", "log_stock_corr")
CHECK = ("stock_slope", "stock_corr", "log_cover_sd", "log_cover_corr")
LEVELS = ("cover_mean", "cover_change")


def fields_for(window):
    # The joint row space of subset sums of current and prior coverage
    # would otherwise isolate certain single-month ratios.
    return tuple(k for k in STATS if window == "early" or k not in LEVELS)


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=P["tol"])


def pin():
    for key, p in CERT.items():
        if key == "live_comovement" and digest(p, True) != P["certificates"][key]:
            # #431 has the same numbers and local ledgers. Verify its exact pre-release
            # encoding after reinstating the original #429 source digest.
            import json
            from hashlib import sha256
            from .live_release_lineage import audit
            old = audit()["numerical"]
            original = read(p)
            script = "scripts/lc_evidence/live_scale_decision.py"
            original["sha256_lf"][script] = old[script]
            data = json.dumps(original,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
            require(sha256(data.encode("utf8")).hexdigest()==P["certificates"][key],
                    "Changed #431 numerical input")
        else:
            require(digest(p, True) == P["certificates"][key], "Changed "+key+" source")
    require(digest(INDEX, True) == P["vintage_index"], "Changed early issues")


def inputs(study, version):
    pin()
    run, live = study/"真实校准_20261225", study/"实据校核_20261225"
    def dated(cert, folder, file, key):
        return mapped(rows(folder/file, read(CERT[cert])["local_sha256"][file]), key)
    prices = dated("emp_market", run/("市场"+version), "monthly.csv", "month")
    routes = dated("emp_routes", run/("工艺"+version), "routes.csv", "month")
    issues = dated("live_plan", live/("排产"+version), "issues.csv", "target")
    scores = dated("live_comovement", live/("价量分解"+version), "changes.csv", "month")
    warm = study/"生产决策_20261220/Mysteel/monthly.csv"
    earlier = mapped(rows(warm, read(INDEX)["private_sha256"][warm.name]), "month")
    extension = dated("forecast_extension", study/"改期与市场_20261225/排产延续A/核验",
                      "monthly.csv", "month")
    require(list(extension) == months("2025-08", "2026-06") and list(scores) == DATES[1:], "Dates")
    source = {**earlier, **extension}
    for i, t in enumerate(DATES):
        x, r, b, a = prices[t], routes[t], issues[t], source[t]
        require(x["rank"] == "10" and x["published"][:7] > t and b["direct"] == "1"
                and a["source_url"] == b["report_source"] and a["reported"] == b["release"]
                and a["unit"] == "t" and a["rates"] == "percent_mom", "Source and units")
        same([float(x[k]) for k in ("sc", "mica", "salt", "recycle", "q")],
             [float(r[k+"_t"]) for k in ("sc", "mica", "salt", "recycle", "primary")])
        same(float(x["q"])+float(x["recycle"]), float(r["total_t"]))
        same([float(a[k]) for k in ("actual_t", "prior_t", "actual_half_t")],
             [float(b[k]) for k in ("reported", "prior", "actual_half")])
        if not i:
            continue
        old = DATES[i-1]
        s = scores[t]
        require(issues[old]["release"] == b["forecast"] == s["forecast"]
                and issues[old]["report_source"] == b["plan_source"]
                and prices[old]["published"] == x["lag_published"] and s["previous"] == old
                and x["day"] == s["day"] and b["release"] == s["release"]
                and x["day"] < b["release"][:10] and b["forecast"][:10] <= x["day"],
                "Adjacent issue and quote clocks")
        same(float(issues[old]["reported"]), float(b["prior"]))
        same(float(issues[old]["actual_half"]), float(b["prior_half"]))
    require([t for t in DATES[1:] if source[t].get("old_t")] == P["expanded"]
            == [t for t in DATES[1:] if "expanded" in issues[t]["flags"]], "Expansion records")

    def values(d, k):
        return np.array([float(d[t][k]) for t in DATES])
    q = values(prices, "q")
    h = values(prices, "mysteel")
    total = values(issues, "reported")
    half = values(issues, "actual_half")
    require(np.flatnonzero(half > 50.).tolist() == [DATES.index(P["broad"])]
            and min(total-half) > 0. and np.all(h == np.round(h)), "Displayed amounts")
    rates = values(source, "actual_pct")[1:]/100.
    require(np.isfinite(rates).all() and np.all(rates > -1.), "Growth factors")
    original = np.array([float(source[t].get("old_t") or issues[t]["reported"]) for t in DATES[1:]])
    pair = lambda q: (q[:-1], q[1:])
    streams = dict(primary=pair(q), including_recycling=pair(q+values(prices, "recycle")),
                   steel=pair(total), previous_in_bulletin=(values(issues, "prior")[1:], total[1:]),
                   original_sample=(total[:-1], original), printed_rate=(total[1:]/(1.+rates), total[1:]))
    require(list(streams) == BASE+P["additional"], "All production measures")
    same(streams["steel"], streams["previous_in_bulletin"])
    same(np.diff(np.log(q)), [float(scores[t]["quantity"]) for t in DATES[1:]])
    same(np.diff(np.log(h)), [float(scores[t]["inventory"]) for t in DATES[1:]])
    early = np.asarray([issues[t]["forecast"][:10] < prices[t]["day"] for t in DATES[1:]])
    first = np.array([t <= "2025-09" for t in DATES[1:]])
    flags = np.array([bool(issues[t]["flags"]) for t in DATES])
    expanded = np.isin(DATES, P["expanded"])
    masks = dict(early=early, initial=early & first, extension=early & ~first, clean=early & ~flags[1:],
                 no_expansion=early & ~(expanded[1:] | expanded[:-1]),
                 both_clean=early & ~(flags[1:] | flags[:-1]))
    for k, n in P["counts"].items():
        require(int(masks[k].sum()) == n, "Coverage "+k)
        if k in MAIN:
            require(masks[k].tolist() == [bool(int(scores[t][k])) for t in DATES[1:]], "Same window")
    selected = [t for t in DATES[1:] if scores[t]["early"] == "1"]
    timing = dict(n=len(selected),
                  lag_at_day=sum(prices[t]["lag_published"][:10] < prices[t]["day"] for t in selected),
                  lag_at_notice=sum(prices[t]["lag_published"][:10] < issues[t]["forecast"][:10]
                                    for t in selected),
                  current_at_day=sum(prices[t]["published"][:10] < prices[t]["day"] for t in selected),
                  flags=int((early & flags[1:]).sum()),
                  expansion=int((early & expanded[1:]).sum()),
                  wide_touches=int((early & ((half[1:] > 50.) | (half[:-1] > 50.))).sum()))
    s = np.array([float(prices[t]["smm"] or "nan") for t in DATES])
    require(np.array_equal(np.isfinite(s), np.r_[True, first]), "No weekly extrapolation")
    info = [dict(month=t, previous=DATES[i], quote=prices[t]["day"], forecast=issues[t]["forecast"],
                 output_release=issues[t]["release"], published=prices[t]["published"],
                 lag_published=prices[t]["lag_published"], label=prices[t]["smm_label"],
                 previous_label=prices[DATES[i]]["smm_label"], flags=issues[t]["flags"],
                 prior_flags=issues[DATES[i]]["flags"],
                 **{k: int(v[i]) for k, v in masks.items()}) for i,t in enumerate(DATES[1:])]
    return streams, h, s, half, masks, timing, info


def changes(q0, q1, i0, i1):
    """X is the level left after the change in stock; v is NOT its growth."""
    require(q0.shape == q1.shape == i0.shape == i1.shape and min(q0.min(), q1.min(),
            i0.min(), i1.min()) > 0. and np.isfinite([q0, q1, i0, i1]).all(), "Observed positive levels")
    x = q1-(i1-i0)
    g, u, v = q1/q0-1., (i1-i0)/q0, x/q0-1.
    c0, c1 = i0/q0, i1/q1
    a, b, z = np.log(q1/q0), np.log(i1/i0), np.log(c1/c0)
    same(g, u+v)
    same(c1-c0, u-c1*g)
    same(z, b-a)
    return dict(zip(FIELDS, (q0, q1, i0, i1, x, g, u, v, c0, c1, c1-c0, a, b, z), strict=True))


def metrics(data, ix):
    require(len(ix) >= 7, "Insufficient changes")
    g, u, v, c, d, a, b, z = (data[k][ix] for k in ("g", "u", "v", "cover1", "d_cover",
                                                 "dlog_q", "dlog_i", "dlog_cover"))
    def cov(x, y):
        return float((x-x.mean())@(y-y.mean())/len(x))
    def rho(x, y):
        return float(cov(x, y)/(x.std()*y.std()))
    def slope(x):
        return cov(g, x)/cov(g, g)
    require(min(x.std() for x in (g, u, v, d, a, b, z)) > 0., "Nonzero variance")
    same(slope(u)+slope(v), 1.)
    same(slope(d)+slope(c*g), slope(u))
    same(rho(g, u)*u.std()/g.std(), slope(u))
    same(z.var(), b.var()+a.var()-2.*cov(a,b))
    return dict(zip(STATS, map(float, (slope(u), slope(v), rho(g, u), rho(g, v), u.std()/g.std(),
                     c.mean(), d.mean(), slope(d), slope(c*g), rho(g, d), z.std(),
                     rho(a, z), rho(a, b))), strict=True))


def exclusions(ix):
    for i in ix:
        yield "change", i+1, ix[ix != i]
    for k in np.unique(np.r_[ix, ix+1]):
        yield "level", k, ix[(ix != k) & (ix+1 != k)]


def envelope(q, h, widths, half, ix, wide=None):
    """Outer sensitivity band. Each wide endpoint cell is shared by both adjacent ratios."""
    widths = np.broadcast_to(widths, q.shape)
    require(q.shape == h.shape and min((q-widths).min(), (h-half).min()) > 0.
            and min(half, widths.min()) >= 0., "Invalid rounding widths")
    n = P["common_bins"] if wide is not None else 1
    lo, hi = [np.tile(t, (n, 1)) for t in (q-widths, q+widths)]
    if wide is not None:
        edges = np.linspace(lo[0, wide], hi[0, wide], n+1)
        lo[:, wide], hi[:, wide] = edges[:-1], edges[1:]
    q0, q1 = lo[:, ix], lo[:, ix+1]
    Q0, Q1 = hi[:, ix], hi[:, ix+1]
    h0, h1 = h[ix]-half, h[ix+1]-half
    H0, H1 = h[ix]+half, h[ix+1]+half
    g = (q1/Q0-1., Q1/q0-1.)
    u = (np.minimum((h1-H0)/Q0, (h1-H0)/q0), np.maximum((H1-h0)/Q0, (H1-h0)/q0))
    a = (np.log1p(g[0]), np.log1p(g[1]))
    z = (np.log(h1/H0)-a[1], np.log(H1/h0)-a[0])

    def norm(x):
        return np.linalg.norm(x, axis=1)
    def geometry(pair):
        x, y = pair
        require((x <= y).all(), "Valid interval")
        v = (x+y)*.5
        d = v-v.mean(1, keepdims=True)
        r = (y-x)*.5
        # Orthogonal centering cannot increase the perturbation norm.
        return d, r, np.maximum(0., norm(d)-norm(r)), norm(d)+norm(r)
    def inner(x, y):
        center = (x[0]*y[0]).sum(1)
        radius = (abs(x[0])*y[1]+abs(y[0])*x[1]).sum(1)+norm(x[1])*norm(y[1])
        return center-radius, center+radius
    def scaled(x, y, denominator, corr):
        l, r = inner(x, y)
        lower, upper = denominator
        require(lower.min() > 0., "Dispersion cannot be separated from zero")
        a = np.minimum(l/lower, l/upper).min()
        b = np.maximum(r/lower, r/upper).max()
        if corr:
            a, b = max(a, -1.), min(b, 1.)
        return [float(a), float(b)]
    x, y, r, s = map(geometry, (g, u, a, z))
    return dict(stock_slope=scaled(x, y, (x[2]**2, x[3]**2), False),
                stock_corr=scaled(x, y, (x[2]*y[2], x[3]*y[3]), True),
                log_cover_sd=[float(s[2].min()/np.sqrt(len(ix))), float(s[3].max()/np.sqrt(len(ix)))],
                log_cover_corr=scaled(r, s, (r[2]*s[2], r[3]*s[3]), True))


def outside_round(band):
    factor = 10**P["precision"]
    return {k: [float(np.floor((l-P["tol"])*factor)/factor), float(np.ceil((h+P["tol"])*factor)/factor)]
            for k, (l,h) in band.items()}


def sensitivity(q, h, ix, name, widths):
    broad = DATES.index(P["broad"])
    ext = []
    if name == "steel":
        conditions = [("display", widths, broad)]
        for sign, tag in [(-1, "low"), (1, "high")]:
            altered = q.copy()
            altered[broad] += sign*widths[broad]
            values = metrics(changes(altered[:-1], altered[1:], h[:-1], h[1:]), ix)
            ext.append(dict(endpoint=tag, **values))
    else:
        n = 3 if name == "primary" else 4
        conditions = [("display", n*P["route_half_t"][0], None),
                      ("coarse", n*P["route_half_t"][1], None)]
    original = metrics(changes(q[:-1], q[1:], h[:-1], h[1:]), ix)
    bounds = {}
    for tag, error, wt in conditions:
        band = envelope(q, h, error, P["stock_half_t"], ix, wt)
        for k, (low, high) in band.items():
            require(all(low-P["tol"] <= point[k] <= high+P["tol"] for point in [*ext, original]),
                    "Point escaped rounding bound")
        bounds[tag] = outside_round(band)
    return bounds, ext


def rounded(data):
    if isinstance(data, dict):
        return {k: rounded(v) for k, v in data.items()}
    if isinstance(data, list):
        return [rounded(v) for v in data]
    return round(data, P["precision"]) if isinstance(data, float) else data


def summarize(streams, h, smm, half, masks, info):
    balances, drops, endpoints = [], [], []
    results = {}
    for name in BASE+P["additional"]:
        q0, q1 = streams[name]
        data = changes(q0, q1, h[:-1], h[1:])
        for i, label in enumerate(info):
            balances.append(dict(series=name, **label, **{k: v[i] for k,v in data.items()}))
        scenarios = {}
        for key in (GROUPS if name in BASE else MAIN):
            ix = np.flatnonzero(masks[key])
            values = metrics(data, ix)
            if name == "primary" and key in MAIN:
                z = read(CERT["live_comovement"])["samples"][key]
                require(round(values["log_stock_corr"], 5) == z["monthly"][5][0], "#431 consistency")
            if name not in BASE:
                # Comparing original-sample rows changes only the identified boundary links.
                # Do not release nested absolute stock or output means.
                scenarios[key] = dict(n=len(ix), **{k:values[k] for k in CHECK})
                continue
            out = dict(n=len(ix), values={k:values[k] for k in fields_for(key)},
                       nonpositive=int((data["x"][ix] <= 0.).sum()))
            deviations = {"change": [], "level": []}
            for mode, i, retained in exclusions(ix):
                val = metrics(data, retained)
                deviations[mode].append(val)
                drops.append(dict(series=name, window=key, omit=mode, month=DATES[i], n=len(retained), **val))
            for mode, subs in deviations.items():
                out[mode] = dict(n=len(subs), **{k: [f(row[k] for row in subs) for f in (min,max)]
                                                for k in CHECK})
            require(np.array_equal(q0[1:], q1[:-1]), "Continuous Q")
            out["bounds"], ext = sensitivity(np.r_[q0[0], q1], h, ix, name, half)
            endpoints.extend([dict(window=key, **r) for r in ext])
            scenarios[key] = out
        if name in BASE:
            i = np.flatnonzero(masks["initial"])
            weekly = changes(q0[i], q1[i], smm[i], smm[i+1])
            for j, k in enumerate(i):
                balances.append(dict(series="smm_"+name, **info[k], **{t: w[j] for t,w in weekly.items()}))
            val = metrics(weekly, np.arange(len(i)))
            scenarios["weekly"] = dict(n=len(i), **{k:val[k] for k in CHECK})
        results[name] = scenarios
    return rounded(results), {"balance.csv": balances, "omissions.csv": drops, "shared.csv": endpoints}


def validate(r):
    pin()
    check_hashes(r, FILES)
    def interval(k, band):
        return (len(band)==2 and np.isfinite(band).all() and band[0] <= band[1]
                and (not k.endswith("_corr") or -1. <= band[0] <= band[1] <= 1.))
    require(set(r) == {"sha256_lf", "local_sha256", "calendar", "series", "records", "retrospective"}
            and r["retrospective"] and list(r["series"]) == BASE+P["additional"]
            and all(len(v)==64 and set(v)<=set("0123456789abcdef") for v in r["local_sha256"].values())
            and set(r["records"]) == set(r["local_sha256"]) == {"balance.csv", "omissions.csv", "shared.csv"},
            "Aggregate schema")
    calendar = r["calendar"]
    require(set(calendar) == {"n", "lag_at_day", "lag_at_notice", "current_at_day", "flags",
                              "expansion", "wide_touches"}
            and calendar["n"] == 22 and calendar["current_at_day"] == 0
            and calendar["flags"] == 7 and calendar["expansion"] == calendar["wide_touches"] == 2
            and 0 <= calendar["lag_at_notice"] <= calendar["lag_at_day"] <= 22, "Window timing")
    omissions = 0
    tol = 2.*10**(-P["precision"])
    for name, group in r["series"].items():
        require(tuple(group) == ((*GROUPS, "weekly") if name in BASE else MAIN), "Survey coverage")
        for label, z in group.items():
            size = P["counts"].get(label, 13)
            require(z["n"] == size, "Window size")
            if label == "weekly" or name not in BASE:
                require(set(z) == {"n", *CHECK} and z["log_cover_sd"] > 0.
                        and all(np.isfinite(list(z.values()))), "Control ledger")
                if name == "previous_in_bulletin":
                    require(all(z[k] == r["series"]["steel"][label]["values"][k] for k in CHECK),
                            "Previous month print")
                continue
            v = z["values"]
            require(set(z) == {"n", "values", "change", "level", "nonpositive", "bounds"}
                    and set(v) == set(fields_for(label)) and np.isfinite(list(v.values())).all()
                    and max(abs(v[k]) for k in v if k.endswith("_corr")) <= 1.
                    and min(v.get("cover_mean", 1.), v["stock_relative_sd"], v["log_cover_sd"]) > 0.
                    and 0 <= z["nonpositive"] <= size, "Aggregates only")
            require(abs(v["stock_slope"]+v["residual_slope"]-1.) <= tol
                    and abs(v["cover_slope"]+v["scale_slope"]-v["stock_slope"]) <= tol,
                    "Stock and residual identities")
            for mode in ("change", "level"):
                d = z[mode]
                require(set(d) == {"n", *CHECK} and (d["n"] == size if mode == "change"
                        else size < d["n"] <= 24)
                        and all(interval(k, d[k]) for k in CHECK), "No omitted-month labels")
                omissions += d["n"]
            require(list(z["bounds"]) == (["display"] if name=="steel" else ["display","coarse"]),
                    "Rounding assumptions")
            for band in z["bounds"].values():
                require(set(band) == set(CHECK) and
                        all(interval(k, band[k]) and band[k][0] <= v[k] <= band[k][1]
                            for k in CHECK), "Rounded enclosure")
    require(r["records"] == {"balance.csv": 23*6+13*3, "omissions.csv": omissions,
                             "shared.csv": 2*len(GROUPS)}, "Complete ledger")
    return r


def run(study, version, dest):
    require(not dest.resolve().is_relative_to(ROOT), "Private outputs outside Git")
    streams, h, smm, half, masks, timing, info = inputs(study, version)
    results, tables = summarize(streams, h, smm, half, masks, info)
    r = dict(sha256_lf=fingerprints(FILES), calendar=timing, series=results, retrospective=True,
             records={k: len(t) for k,t in tables.items()})
    return validate(finish(private_directory(dest), r, tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--version", choices=["A","B"], required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    result = run(args.study, args.version, args.dest)
    if args.public:
        write_json(OUT, result)
    elif OUT.exists():
        require(result == read(OUT), "Unexpected reproduction")
    print("Validated", args.version, result["records"])
