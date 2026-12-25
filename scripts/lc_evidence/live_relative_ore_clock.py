"""#408B. Independent statistical recheck and fixed calendar controls for pre-event comparisons."""
import argparse
from math import fsum, log, sqrt
from pathlib import Path

import numpy as np

from . import live_relative_ore as main
from .record import (ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     mapped, months, private_directory, read, require, rows, write_json)

DOC = ROOT/"references/lc_evidence_live_relative_ore_clock_20261225.json"
require(digest(DOC, True) == "d8626320423e84c4daabc1d8e96dc12f4062a14992fa5fce19df7300d91ed6d9",
        "Clock extension registration")
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*main.FILES, main.OUT, DOC, Path(__file__).resolve()]
EPS = main.EPS


def dates(common, month, rank):
    """A known count of prior common days, including none of today's quotes."""
    within = [d for d in sorted(common) if d[:7] == month]
    require(rank in P["cutoffs"] and len(within) >= max(rank, 1), "Available fixed common day")
    return month+"-01" if rank == 0 else within[rank-1]


def direct(common, cutoff):
    chosen = sorted((d for d in common if d < cutoff), reverse=True)[:10]
    require(len(chosen) == 10, "Ten genuinely earlier observations")
    def difference(k):
        return log(fsum(common[t][k] for t in chosen[:5])/fsum(common[t][k] for t in chosen[5:]))
    out = dict(wind=difference("wind"))
    for kind, label in (("cost", ""), ("ore", "ore_")):
        x, y = difference(label+"sc"), difference(label+"mica")
        out[kind+"_change"] = x-y
        out[kind+"_shared"] = .5*(x+y)
    return list(reversed(chosen)), out


def independent(x, y, controls=None):
    """Covariance via scalar sums and, if needed, an explicit two-control projection."""
    if len(x) < 4:
        return None
    def center(z):
        mean = fsum(z)/len(z)
        return [v-mean for v in z]
    def dot(u, v):
        return fsum(i*j for i, j in zip(u, v, strict=True))
    def residual(z):
        u, v = map(center, controls)
        a, b, c = dot(u, u), dot(u, v), dot(v, v)
        e, f = dot(u, z), dot(v, z)
        det = a*c-b*b
        require(det > 0., "Independent nuisance regression")
        return [t-((e*c-f*b)*i+(f*a-e*b)*j)/det for t, i, j in zip(z, u, v, strict=True)]
    x, y = center(x), center(y)
    if controls is not None:
        x, y = residual(x), residual(y)
    if min(max(x)-min(x), max(y)-min(y)) < EPS:
        return None
    return dot(x, y)/sqrt(dot(x, x)*dot(y, y))


def verify_score(seq, signal, key, result):
    x, y = ([float(r[k]) for r in seq] for k in (signal, key))
    def compare(a, b):
        if a is None or b is None:
            require(a is None and b is None, "Zero variance handling")
        else:
            close(a, b, 1.e-9)
    compare(result["corr"], independent(x, y))
    hit = [i for i, (u, v) in enumerate(zip(x, y, strict=True)) if
           min(abs(u), abs(v)) > EPS and u*v < 0.]
    robust = sum(int((x[i] < 0 and seq[i].get(key+"_low", y[i]) > EPS) or
                     (x[i] > 0 and seq[i].get(key+"_high", y[i]) < -EPS)) for i in hit)
    require(result["inverse"] == len(hit) and result["robust"] == robust, "Opposite signs")
    if "partial" in result:
        controls = [[r[k] for r in seq] for k in ("wind", signal.split("_")[0]+"_shared")]
        compare(result["partial"], independent(x, y, controls))
    if "halves" in result:
        mid = len(x)//2
        compare(result["halves"][0], independent(x[:mid], y[:mid]))
        compare(result["halves"][1], independent(x[mid:], y[mid:]))
    if "omit" in result:
        exclusions = []
        for z in seq:
            dates_used = set([z["month"], z["previous"]])
            if z["dates"]:
                dates_used.update(day[:7] for day in z["dates"].split("|"))
            else:
                dates_used.update([z["left"], z["right"]])
            exclusions.append(dates_used)
        corr = []
        for omit in sorted(set().union(*exclusions)):
            selected = [i for i, used in enumerate(exclusions) if omit not in used]
            value = independent([x[i] for i in selected], [y[i] for i in selected])
            if value is not None:
                corr.append(value)
        require(len(corr) == result["omissions"], "All original-month deletions")
        if corr:
            compare(result["omit"][0], min(corr))
            compare(result["omit"][1], max(corr))
        else:
            require(result["omit"] is None, "Degenerate omission result")


def selected(row, group):
    scope = P["samples"].get(group)
    if isinstance(scope, list):
        return scope[0] <= row["month"] <= scope[1]
    if group == "later":
        return "2024-05" <= row["month"] <= "2025-09"
    if group == "price_supported":
        return row["supported"] == 1
    require(group in ("joint_miss", "price_fit"), "Registered sample")
    return row["miss"] == int(group == "joint_miss")


def replay(study, version, common, linked, result):
    # Alternative joins use daily matched prices only and direct rate and quantity ratios.
    route = mapped(main.source(study, version, "emp_routes", "routes.csv"), "month")
    monthly = {}
    for t in main.LEVELS:
        days = [d for d in common if d[:7] == t]
        monthly[t] = {k: fsum(common[d][k] for d in days)/len(days)
                      for k in ("wind", *main.SOURCES)}
    originals = main.levels(study, version)
    shocks = main.panel(study, version)
    for k in main.SOURCES:
        y = [log(monthly[t][k])-log(originals[t]["cpi"]) for t in main.LEVELS]
        values = [v-.75*u for u, v in zip(y, y[1:])]
        mean = fsum(values[:17])/17
        sigma = sqrt(fsum((z-mean)**2 for z in values[:17])/16)
        for z, row in zip(values, shocks, strict=True):
            close(row[k], z-mean, 1.e-12)
            close(row[k+"_z"], (z-mean)/sigma, 1.e-12)
    for row in linked:
        t, s = row["month"], row["previous"]
        for target, key in (("relative_q", "_t"), ("relative_u", "_pct")):
            def relative(month):
                return float(route[month]["sc"+key])/float(route[month]["mica"+key])
            close(row[target], log(relative(t)/relative(s)), 1.e-12)
        if row["offset"] == "pre":
            keys, v = direct(common, min(row["bulletin"], row["quote"]))
            require(keys == row["dates"].split("|"), "Announcement day excluded")
        else:
            k = main.LEVELS.index(t)-int(row["offset"])
            a, b = main.LEVELS[k-1:k+1]
            require((a, b) == (row["left"], row["right"]), "Lagged months")
            diff = {key: log(monthly[b][key])-log(monthly[a][key]) for key in monthly[b]}
            v = dict(ore_change=diff["ore_sc"]-diff["ore_mica"], cost_change=diff["sc"]-diff["mica"],
                     wind=diff["wind"], ore_shared=(diff["ore_sc"]+diff["ore_mica"])/2.,
                     cost_shared=(diff["sc"]+diff["mica"])/2.)
        for key, z in v.items():
            close(row[key], z, 1.e-11)
    count = 0
    for group, sets in result["cases"].items():
        for offset, cases in sets.items():
            seq = [z for z in linked if z["offset"] == offset and selected(z, group)]
            for signal, entries in cases.items():
                for key, data in entries.items():
                    verify_score(seq, signal, key, data)
                    count += 1
    return count


def run(study, version, books, fx):
    require(digest(main.OUT, True) == P["parent_report"], "Original report")
    base = main.validate(read(main.OUT))
    linked, _, coverage = main.records(study, version, books, fx)
    require(all(value == base["coverage"][k] for k, value in coverage.items())
            and coverage["common"] == 711, "Exact common dates")
    common, _ = main.raw_daily(study, version, books, fx, main.levels(study, version))
    count = replay(study, version, common, linked, base)
    fixed, groups, timing = [], {}, {}
    for rank in P["cutoffs"]:
        group = []
        for row in linked:
            if row["offset"] != "0":
                continue
            cutoff = dates(common, row["month"], rank)
            days, value = direct(common, cutoff)
            cross = main.before(common, cutoff, cutoff)
            require(days == cross["days"].split("|"), "Earlier common dates")
            for key, z in value.items():
                close(z, cross[key], 1.e-13)
            item = dict(row, offset=str(rank), left=days[0][:7], right=days[-1][:7],
                        dates="|".join(days), cutoff=cutoff, **value)
            # No filtered monthly innovations are associated with a ten-day contrast.
            for key in main.P["signals"][2:]:
                item[key] = None
            group.append(item)
        review = [z for z in group if z["quote"]]
        timing[str(rank)] = dict(n=len(group), reviewed=len(review),
                                  post=sum(z["dates"].split("|")[-1] >= min(z["bulletin"], z["quote"])
                                           for z in review))
        for label in P["samples"]:
            seq = [z for z in group if selected(z, label)]
            out = {}
            for signal in P["signals"]:
                out[signal] = {}
                for k in P["targets"]:
                    if k.endswith("_gap") and isinstance(P["samples"][label], list):
                        continue
                    z = main.score(seq, signal, k, label)
                    verify_score(seq, signal, k, z)
                    out[signal][k] = z
            groups.setdefault(label, {})[str(rank)] = out
        fixed.extend(group)
    cert = dict(sha256_lf=fingerprints(FILES), design=P, clocks=timing, samples=groups,
                parent_checks=count, rows=len(fixed))
    return cert, {"fixed.csv": fixed}


def validate(c):
    check_hashes(c, FILES)
    require(c["design"] == P and c["parent_checks"] > 0 and c["rows"] == 96 and
            set(c["samples"]) == set(P["samples"]) and set(c["local_sha256"]) == {"fixed.csv"},
            "All clocks and sample splits")
    for k, v in c["samples"].items():
        n = P["samples"][k]
        n = len(months(*n)) if isinstance(n, list) else int(n)
        require(list(v) == list(map(str, P["cutoffs"])), "No omitted rank")
        for clock in v.values():
            require(list(clock) == P["signals"], "Scope")
            for records in clock.values():
                require(list(records) == (P["targets"][:6] if k in ("long", "earlier", "review")
                                          else P["targets"]), "Original or truncated change support")
                require(all(z["n"] == n and 0 <= z["robust"] <= z["inverse"] <= n
                            for z in records.values()), "Window length")
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--version", choices=["A", "B"], required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--fx", type=Path, default=main.inp.FX)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    summary, tables = run(args.study, args.version, args.books, args.fx)
    report = validate(finish(private_directory(args.dest), summary, tables))
    if args.public:
        write_json(OUT, report)
    elif OUT.exists():
        require(read(OUT) == report, "Different reconstruction")
    print(report["parent_checks"], report["rows"], report["local_sha256"])
