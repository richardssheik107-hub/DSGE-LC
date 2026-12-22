"""Do registered LC warehousing levels and flows line up with dated near- and far-contract quotes?"""
import argparse
from pathlib import Path

import numpy as np

from . import warrant_clock_inputs as wi, warrant_clock_math as m, warrant_clock_curve as term
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

FILES = [*wi.FILES, *term.FILES, Path(m.__file__).resolve(),
         Path(__file__).with_name("warrant_clock_verify.py").resolve(), Path(__file__).resolve()]
OUT = VERIFY/"lc_evidence_warrant_clock_20261223.json"
DAYS = [i-1 for i in wi.PLAN["sessions"]]
SPANS = [(i-1, j-1) for i, j in wi.PLAN["spans"]]
VARIANTS = {"all": (0, 20, "w"), "to_july": (0, 19, "w"), "joint": (5, 20, "w"),
            "detailed": (8, 20, "w"), "fixed": (8, 20, "fixed"),
            "fixed_to_july": (8, 19, "fixed"), "listed": (8, 20, "listed")}


def no_site(z, k):
    x = z["omit"+str(k)][8:]
    b, h = [(z["f1"]-z[t])[8:] for t in ("p", "f2")]
    def pair(i, j):
        return [m.corr(x[:, i], a[:, i] if i == j else a[:, j]-a[:, i]) for a in (b, h)]
    return {m.span_name(i, j): pair(i, j) for i, j in [(i, i) for i in DAYS]+SPANS}


def controls(z):
    valid = np.isfinite(z["s1"]+z["s2"]).all(1)
    require(np.array_equal(np.flatnonzero(~valid), [19]), "Settlement availability")
    out = {}
    for name, (start, stop, stock) in VARIANTS.items():
        ix = np.arange(start, stop)
        field = m.panel(z, ix, DAYS, SPANS, stock=stock,
                        full=name in ("all", "detailed", "fixed"))
        out[name] = dict(primary=field, earlier=m.panel(z, ix, DAYS, SPANS, stock=stock, lag=2))
        if stop == 19:
            out[name]["settlement"] = m.panel(z, ix, DAYS, SPANS, stock=stock, field="s")
    return out


def validate_stat(v, n):
    if not isinstance(v, dict):
        require(v is None or abs(v) <= 1.+1.e-11, "Correlation range")
        return
    close(v["within"]+v["between"], v["raw"], 1.e-11)
    for k in ("raw", "spearman", "by_cycle", "by_year", "by_both"):
        validate_stat(v[k], n)
    require(list(v["per_group"]) == m.GROUP, "Calendar groups")
    for k, c in v["remove"].items():
        require(c["available"] <= c["cases"] == n-int(k)+1, "Deletion coverage")
        if c["available"]:
            lo, hi = c["span"]
            require(-1.-1.e-11 <= lo <= hi <= 1.+1.e-11, "Deletion envelope")


def base(x):
    return x["raw"] if isinstance(x, dict) else x


def verify_section(s, time, ref):
    n = s["n"]
    require(list(s["levels"]) == [str(k+1) for k in DAYS] and
            list(s["movements"]) == [m.span_name(i, j) for i, j in SPANS], "Timing")
    for key, v in {**s["levels"], **s["movements"]}.items():
        for name in ["basis", "curve", "am_spot", "curve30"]:
            validate_stat(v[name], n)
        b, far, spread = v["association_split"]
        close(b, far+spread, 1.e-11)
        close(b, base(v["basis"]), 1.e-11)
        p = v["projected"]
        for y in p.values():
            close(y[0], y[1]+y[2], 1.e-11)
        for b, h, f in zip(p["basis"], p["curve"], p["far"], strict=True):
            close(b, h+f, 1.e-11)
        close(p["basis"][1], v["growth_stock"]*base(v["basis"])*v["relative_scale"], 1.e-11)
        if key in s["levels"]:
            close(v["relative_scale"], 1., 1.e-11)
            if ref is not None and time != "settlement":
                close(p["basis"][0], ref["correlations"][int(key)-1], 1.e-11)
        else:
            for row in v["following"].values():
                validate_stat(row["net"], n)
                if "reg" in row:
                    close(row["reg"]+row["minus_cancel"], base(row["net"]), 1.e-11)
            if ref is not None and time != "settlement":
                close(p["basis"][0], ref["spans"][key]["reprice"], 1.e-11)


def validate(r):
    check_hashes(r, FILES)
    require(r["plan"] == wi.PLAN and r["checks"] == read(wi.CROSS), "Scope")
    require(r["term_plan"] == read(term.PLAN), "Curve plan")
    term.validate(r["curve"], r["groups"])
    a = r["audit"]
    require(a["third_after_tape"] == 2 and a["archive"] == a["midnight"], "Calendar labels")
    require((a["days"], a["archive"], a["details"], a["overlap"], a["detail_lines"],
             a["updated_later"]) == (443, 436, 284, 277, 5657, 284), "Receipt dates")
    require(a["fixed"] == wi.FIXED and a["missing_previous_source"] == 0
            and list(r["omit_one"]) == wi.FIXED, "Coverage")
    for key, v in read(wi.REPORTS).items():
        if "sha256" in v:
            require(a["reports"][key] == v["sha256"], "Report")
    require([z["date"] for z in a["deadlines"]] == wi.DATES and
            [z["minimum_unseen"] is None for z in a["deadlines"]] == [True, True, False, False, False],
            "Frequency")
    require(r["group_order"] == m.GROUP and r["association_order"] == ["full", "far", "curve"]
            and r["projection_order"] == ["total", "linear_W", "orthogonal"], "Signs")
    for event in a["deadlines"]:
        if event["minimum_unseen"] is not None:
            close(event["previous"]+event["registrations"]-event["cancellations"], event["closing"])
            close(event["minimum_unseen"], max(0, event["previous"]-event["cancellations"]))
            require(event["minimum_if_sites_fixed"] >= event["minimum_unseen"], "Bound")
    reference = read(wi.quote.OUT)["panels"]
    require(list(r["groups"]) == list(VARIANTS), "Cohorts")
    for name, c in r["groups"].items():
        start, stop, _ = VARIANTS[name]
        ref = reference[{"all": "full", "joint": "joint"}[name]]["primary"] if name in ("all", "joint") else None
        require(list(c) == ["primary", "earlier"]+(["settlement"] if stop == 19 else []), "Replays")
        for time, section in c.items():
            require(section["n"] == sum(section["n_by_cycle"]) == stop-start, "Support")
            verify_section(section, time, ref)
    return r


def run(base_path, quotes, reports, out):
    private_directory(out)
    z, audit, archive = wi.market_data(base_path, quotes, reports)
    r = dict(plan=wi.PLAN, checks=read(wi.CROSS), term_plan=read(term.PLAN),
             curve=term.audit(z, DAYS, SPANS), sha256_lf=fingerprints(FILES), audit=audit,
             group_order=m.GROUP, association_order=["full", "far", "curve"],
             projection_order=["total", "linear_W", "orthogonal"], groups=controls(z),
             omit_one={k: no_site(z, i) for i, k in enumerate(wi.FIXED)})
    return finish(out, validate(r), {"clock.csv": archive})


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    for key in ("base", "quotes", "reports", "out"):
        cmd.add_argument("--"+key, type=Path)
    cmd.add_argument("--publish", action="store_true")
    args = cmd.parse_args()
    inputs = (args.base, args.quotes, args.reports, args.out)
    if any(inputs) or args.publish:
        require(all(inputs), "All paths required")
        result = run(*inputs)
        if args.publish:
            write_json(OUT, result)
        print("Replayed archived LC warrants and quote clocks")
    else:
        validate(read(OUT))
        print("Verified public identities and source hashes only")
