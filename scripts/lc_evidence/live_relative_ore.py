"""#408. Two input routes, shifts in plant activity and signed conditional gaps."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from itertools import product
from math import fsum, log, sqrt
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from . import emp_inputs_panel as inp
from .record import (ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     mapped, months, private_directory, read, require, rows, write_json)

DOC = ROOT/"references/lc_evidence_live_relative_ore_20261225.json"
require(digest(DOC, True) == "ddcae724850cabc984bcc032bd47aad2c54f9b3ecf7136aeaadca385b822754d",
        "Frozen ore design")
P = read(DOC)
OUT = VERIFY/DOC.name
CERT = {k: VERIFY/f"lc_evidence_{k}_20261225.json" for k in P["sources"]}
DESIGN = ROOT/"references/lc_evidence_emp216_20261225.json"
ANCHOR = ROOT/"references/lc_evidence_emp_anchor_20261225.json"
FILES = list(dict.fromkeys([*inp.FILES, *CERT.values(), DOC, DESIGN, ANCHOR, Path(__file__).resolve()]))
LEVELS = months(*P["levels"])
PRE = LEVELS.index(P["train_end"])
WINDOWS = {k: months(*v) for k, v in P["windows"].items()}
EPS = P["epsilon"]
SOURCES = dict(sc="cost_spodumene_cny_t", mica="cost_lepidolite_cny_t", ore_sc="sc6_cny_t",
               ore_mica="mica_cny_t")
BASE = {"emp_inputs": "投入", "emp_routes": "工艺", "emp216": "216", "live_plan": "排产",
        "live_supply_gap": "锁价检查"}
PRIOR = {"sc": "spodumene", "mica": "mica", "ore_sc": "sc6", "composite": "composite"}


def certificate(name):
    require(digest(CERT[name], True) == P["sources"][name], "Prior report "+name)
    return read(CERT[name])


def source(study, version, name, file):
    require(version in ("A", "B"), "Independent archive")
    folder = "实据校核_20261225" if name.startswith("live") else "真实校准_20261225"
    sub = (("成本幅度A" if version == "A" else "成本幅度复核")
           if name == "emp_costscale" else BASE[name]+version)
    root = Path(study)/folder/sub
    meta = certificate(name)
    require(meta == read(root/"audit.json"), "Archived source "+name)
    return rows(root/file, meta["local_sha256"][file])


def levels(study, version):
    items = mapped(source(study, version, "emp_inputs", "inputs.csv"), "month")
    return {t: {k: float(items[t][field]) for k, field in
                dict(**SOURCES, cpi="cpi").items()} for t in LEVELS}


def filter_pair(values, cpi, train, rho):
    """Fixed first differences of filtered log prices with pre-window centering."""
    require(1 < train < len(values) and len(values) == len(cpi) and 0 <= rho < 1.,
            "Training support")
    y = [log(x/p) for x, p in zip(values, cpi, strict=True)]
    u = [b-rho*a for a, b in zip(y, y[1:])]
    mean, sd = fmean(u[:train]), stdev(u[:train])
    require(sd > 0., "Nondegenerate pre-period")
    return [(v-mean, (v-mean)/sd) for v in u], sd


def differences(row):
    for prefix in ("", "ore_"):
        for suffix in ("", "_z"):
            a, b = (row[prefix+k+suffix] for k in ("sc", "mica"))
            row[prefix+"spread"+suffix] = a-b
            row[prefix+"common"+suffix] = .5*(a+b)
    return row


def panel(study, version="A"):
    """34 ordered months from 2022-12 through 2025-09. No new fit beyond April 2024.

    sc, mica and composite: exact #344 centered log cost innovations. ore_sc,
    ore_mica: analogous quote innovations. Suffix _z divides each route by
    its own pre-window SD. [ore_]spread[_z] and [ore_]common[_z] are their
    difference and half-sum. No time lag applied. Rows with train == 1 are
    the 17 pre-window changes. All returned values are for local use only.
    """
    table = levels(study, version)
    f = certificate("emp_costscale")["settings"]
    past = source(study, version, "emp_costscale", "scales.csv")
    w, v = read(ANCHOR)["shares"][:2]
    for row in table.values():
        row["composite"] = (w*row["sc"]+v*row["mica"])/(w+v)
    cpi = [u["cpi"] for u in table.values()]
    result = [dict(month=t, train=int(t <= P["train_end"])) for t in LEVELS[1:]]
    for name in (*SOURCES, "composite"):
        series = [x[name] for x in table.values()]
        residual, sd = filter_pair(series, cpi, PRE, P["rho"])
        # Independent vectorized check, using an additive log deflator.
        y = np.log(series)-np.log(cpi)
        check = y[1:]-P["rho"]*y[:-1]
        check -= check[:PRE].mean()
        np.testing.assert_allclose(check, np.asarray(residual)[:, 0], rtol=0., atol=1.e-13)
        close(sd, float(check[:PRE].std(ddof=1)), 1.e-13)
        if name in PRIOR:
            key = PRIOR[name]
            filed = [u for u in past if u["field"] == key]
            close(sd, f[key]["sigma"], 1.e-13)
            sd = f[key]["sigma"]
        for i, (row, (innovation, _)) in enumerate(zip(result, residual, strict=True)):
            if name in PRIOR:
                prior = filed[i]
                require((prior["month"], int(prior["train"])) == (row["month"], row["train"]),
                        "#344 exact clock")
                close(innovation, float(prior["innovation"]), 1.e-13)
                innovation = float(prior["innovation"])
            row[name] = innovation
            row[name+"_sigma"] = sd
            row[name+"_z"] = innovation/sd
    require(len(result) == 34 and sum(z["train"] for z in result) == PRE == 17, "No extra dates")
    return [differences(z) for z in result]


def raw_daily(study, version, books, fx, prices):
    """Re-read original cost and ore sheets, require exact-day CFETS and verify printed units."""
    from scripts.prepare_cost_proxy import read_workbook
    core = mapped(rows(inp.CORE), "month")
    cpi, parity, _, hashes = inp.macro(core, fx)
    quotes, _, sources = inp.vendors(books, core)
    src = certificate("emp_inputs")["sources"]
    require(src["cfets_sha256"] == hashes and src["workbooks"] ==
            {k: v["sha256"] for k, v in sources.items()}, "Workbook and FX dated source")
    expected = read(inp.COST_META)["source"]
    costs, state = read_workbook(books/expected["file"])
    require(state == expected and state["sha256"] == sources["smm"]["sha256"], "Cost source")
    by_day = defaultdict(dict)
    for day, (usd, mica) in quotes.items():
        if day[:7] in prices:
            require(day in parity and min(usd, mica, parity[day]) > 0., "Exact-day parity")
            by_day[day].update(ore_sc=usd*parity[day], ore_mica=mica)
    unpriced = 0
    for z in costs:
        day = z["date"]
        if day[:7] in prices:
            if z["cost"] is None:
                unpriced += 1
                continue
            key = {"spodumene": "sc", "lepidolite": "mica"}[z["route"]]
            by_day[day][key] = z["cost"]
    quote = read(DESIGN)["series"]
    require(quote["B"]["series"] == "lc_battery_wind" and quote["B"]["unit"] == "元/吨" and
            all(not any(w in item["name"] for w in ("辉石", "云母")) for item in quote.values()),
            "216 has product quotes only for this comparison")
    daily = source(study, version, "emp216", "daily.csv")
    for row in daily:
        if row["column"] == "B" and row["day"][:7] in prices:
            require(row["series"] == quote["B"]["series"] and row["unit"] == quote["B"]["unit"]
                    and float(row["value"]) == float(row["raw"]) > 0., "Wind unit")
            require("wind" not in by_day[row["day"]], "Repeated daily price")
            by_day[row["day"]]["wind"] = float(row["value"])
    monthly = mapped([z for z in source(study, version, "emp216", "monthly.csv") if z["column"] == "B"],
                     "month")
    counts = defaultdict(int)
    for t in LEVELS:
        close(prices[t]["cpi"], cpi[t], 1.e-10)
        prices[t]["wind"] = float(monthly[t]["mean"])
        for key in (*SOURCES, "wind"):
            values = [z[key] for d, z in by_day.items() if d[:7] == t and key in z]
            close(fmean(values), prices[t][key], 1.e-8)
            if key == "wind":
                require(len(values) == int(monthly[t]["count"]), "Monthly Wind observations")
            counts[key] += len(values)
    for col, other in (("sc", "mica"), ("ore_sc", "ore_mica")):
        require({d for d, z in by_day.items() if col in z} == {d for d, z in by_day.items() if other in z},
                "Within-pair daily clocks")
    common = {d: by_day[d] for d in sorted(by_day) if set(by_day[d]) == {*SOURCES, "wind"}}
    require(counts["sc"] == counts["mica"] == 711, "Complete quote months")
    return common, dict(counts=dict(counts), common=len(common), missing_cost_cells=unpriced,
                        first=LEVELS[0], last=LEVELS[-1])


def movement(a, b):
    change = {name: log(b[name]/a[name]) for name in (*SOURCES, "wind")}
    out = dict(wind=change["wind"])
    for group, prefix in (("ore", "ore_"), ("cost", "")):
        x, y = (change[prefix+k] for k in ("sc", "mica"))
        out[group+"_change"] = x-y
        out[group+"_shared"] = (x+y)*.5
        # Constant ore coefficients and a common price deflator cancel.
        close(x-y, log(b[prefix+"sc"]/b[prefix+"mica"])-log(a[prefix+"sc"]/a[prefix+"mica"]), 1.e-13)
    return out


def before(common, bulletin, day):
    """Two disjoint five-observation means, all five series on the very same pre-event days."""
    cutoff = min(bulletin[:10], day)
    days = sorted(common)
    j = bisect_left(days, cutoff)
    require(j >= 10, "Earlier matched quotes unavailable")
    selected = days[j-10:j]
    require(len(selected) == 10 and max(selected) < cutoff, "Date leakage")
    blocks = [{k: fmean(common[d][k] for d in ss) for k in (*SOURCES, "wind")}
              for ss in (selected[:5], selected[5:])]
    return dict(**movement(*blocks), first=selected[0], last=selected[-1],
                cutoff=cutoff, days="|".join(selected))


def target(a, b):
    """Route output, operating rate and their implied denominator in log changes."""
    q = [log(float(b[k+"_t"])/float(a[k+"_t"])) for k in ("sc", "mica", "salt")]
    u0, u1 = [np.array([float(z[k+"_pct"])/100. for k in ("sc", "mica", "salt")]) for z in (a, b)]
    require(min(u0.min(), u1.min()) > .005, "Rate display bins")
    rest = log((float(b["mica_t"])+float(b["salt_t"]))/(float(a["mica_t"])+float(a["salt_t"])))
    s, t = [float(z["mica_t"])/(float(z["mica_t"])+float(z["salt_t"])) for z in (a, b)]
    def avg(x, y):
        return (x-y)/log(x/y) if abs(x-y) > EPS else .5*(x+y)
    w = avg(s, t)/(avg(s, t)+avg(1.-s, 1.-t))
    close(w*q[1]+(1-w)*q[2], rest, 1.e-10)
    def rates(v):
        return dict(sc_rate=v[0], relative_u=v[0]-v[1], rel_rate=v[0]-w*v[1]-(1-w)*v[2],
                    relative_base=q[0]-q[1]-v[0]+v[1])
    mid = rates(np.log(u1/u0))
    bounds = []
    for z in (-1, 1):
        error = .005*z*np.array([1., -1., -1.])
        bounds.append(rates(np.log((u1+error)/(u0-error))))
    y = dict(relative_q=q[0]-q[1], sc_q=q[0], rel_q=q[0]-rest, **mid)
    for k, v in mid.items():
        lo, hi = sorted(float(b[k]) for b in bounds)
        require(lo <= v <= hi, "Rate rounding bounds")
        y[k+"_low"], y[k+"_high"] = lo, hi
    return y


def records(study, version, books, fx):
    prices = levels(study, version)
    innovations = mapped(panel(study, version), "month")
    common, coverage = raw_daily(study, version, books, fx, prices)
    dx = {}
    for a, b in zip(LEVELS, LEVELS[1:]):
        z = innovations[b]
        dx[b] = dict(**movement(prices[a], prices[b]), ore_innovation=z["ore_spread"],
                     cost_innovation=z["spread"], ore_spread_z=z["ore_spread_z"], spread_z=z["spread_z"])
    route = mapped(source(study, version, "emp_routes", "routes.csv"), "month")
    earlier = mapped([v for v in source(study, version, "live_supply_gap", "slices.csv")
                      if v["label"] == "spot_real"], "month")
    plans = mapped(source(study, version, "live_plan", "issues.csv"), "target")
    require(list(earlier) == WINDOWS["review"], "Fixed #402 months")
    target_rows = []
    for t in WINDOWS["long"]:
        i = LEVELS.index(t)
        prior = LEVELS[i-1]
        y = target(route[prior], route[t])
        row = dict(month=t, previous=prior, supported=None, miss=None, flagged=None,
                   quote=None, bulletin=None, q_gap=None, sc_q_gap=None, rel_q_gap=None, **y)
        if t in earlier:
            v, issue = earlier[t], plans[t]
            require(issue["forecast"][:10] == v["stamp"] and v["date"][:7] == t, "Announcement date")
            for k in ("sc_rate", "sc_q", "rel_q", "rel_rate"):
                close(float(v[k+"_actual"]), float(y[k]), 1.e-10)
                if k.endswith("rate"):
                    for a, b in (("_low", "_min"), ("_high", "_max")):
                        close(float(v[k+b]), float(y[k+a]), 1.e-10)
            row.update(supported=int(v["supported"]), quote=v["date"], bulletin=v["stamp"],
                       flagged=int(bool(v["flags"])))
            if row["supported"]:
                for k in ("q_gap", "sc_q_gap", "rel_q_gap"):
                    row[k] = float(v[k])
                row["miss"] = int(abs(row["q_gap"]) > EPS)
        target_rows.append(row)
    linked = []
    for r in target_rows:
        i = LEVELS.index(r["month"])
        for lag in (0, 1, 2):
            left, right = LEVELS[i-lag-1:i-lag+1]
            linked.append(dict(**r, offset=str(lag), left=left, right=right, **dx[right], dates=None))
        if r["quote"]:
            b = before(common, r["bulletin"], r["quote"])
            linked.append(dict(**r, offset="pre", left=b["first"][:7], right=b["last"][:7],
                               **{k: b.get(k) for k in dx[LEVELS[i]]}, dates=b["days"]))
    require(len(linked) == 32*3+14, "All common windows")
    return linked, list(innovations.values()), coverage


def subset(row, group):
    if group in WINDOWS:
        return row["month"] in WINDOWS[group]
    if group == "price_supported":
        return bool(row["supported"])
    return row["miss"] == int(group == "joint_miss")


def incident(r):
    dated = {r["month"], r["previous"], r["left"], r["right"]}
    if r["dates"]:
        dated.update(z[:7] for z in r["dates"].split("|"))
    return dated


def correlation(x, y):
    if len(x) < 4 or min(np.ptp(x), np.ptp(y)) < EPS:
        return None
    a, b = x-x.mean(), y-y.mean()
    value = float(np.dot(a, b)/sqrt(float((a@a)*(b@b))))
    close(value, float(np.corrcoef(x, y)[0, 1]), 1.e-9)
    return value


def partial(x, y, u, v):
    """Residual correlation of the two series given Wind and the pair mean."""
    design = np.column_stack([np.ones(len(x)), u, v])
    require(np.linalg.matrix_rank(design) == 3, "Two-control rank")
    both = np.column_stack([x, y])
    residual = both-design@np.linalg.lstsq(design, both, rcond=None)[0]
    result = correlation(*residual.T)
    q, _ = np.linalg.qr(design, mode="reduced")
    check = correlation(*(both-q@(q.T@both)).T)
    if result is not None:
        close(result, check, 1.e-9)
    else:
        require(check is None, "Partial degeneracy")
    return result


def score(seq, signal, target_name, group):
    def values(k):
        return np.asarray([row[k] for row in seq], dtype=float)
    x, y = values(signal), values(target_name)
    require(np.isfinite(x).all() and np.isfinite(y).all() and len(x) >= 5, "Available dates only")
    inverse = int(np.sum(((x > EPS) & (y < -EPS)) | ((x < -EPS) & (y > EPS))))
    robust = inverse
    if target_name+"_low" in seq[0]:
        robust = int(np.sum(((x > EPS) & (values(target_name+"_high") < -EPS)) |
                            ((x < -EPS) & (values(target_name+"_low") > EPS))))
    n = len(x)
    z = dict(n=n, valid=int(np.sum((abs(x) > EPS) & (abs(y) > EPS))),
             inverse=inverse, robust=robust, corr=correlation(x, y))
    if n >= 10 and signal.endswith("_change"):
        z["partial"] = partial(x, y, values("wind"), values(signal.split("_")[0]+"_shared"))
    if group in ("long", "review"):
        z["halves"] = [correlation(x[cut], y[cut]) for cut in (slice(None, n//2), slice(n//2, None))]
    if n >= 10:
        masks = [incident(row) for row in seq]
        results = []
        for t in sorted(set().union(*masks)):
            keep = np.array([t not in mask for mask in masks])
            value = correlation(x[keep], y[keep])
            if value is not None:
                results.append(value)
        z["omit"] = [min(results), max(results)] if results else None
        z["omissions"] = len(results)
    return z


def run(study, version, books, fx):
    linked, innovations, coverage = records(study, version, books, fx)
    cases, sizes = {}, {}
    for group in [*WINDOWS, *P["subsets"]]:
        cases[group] = {}
        for lag in ("0", "1", "2", "pre"):
            if lag == "pre" and group in ("long", "later"):
                continue
            seq = [r for r in linked if r["offset"] == lag and subset(r, group)]
            sizes.setdefault(group, len(seq))
            require(len(seq) == sizes[group], "Common offsets")
            block = {}
            for signal, k in product(P["signals"], P["targets"]):
                if lag == "pre" and not signal.endswith("_change"):
                    continue
                if k.endswith("_gap") and group not in P["subsets"]:
                    continue
                block.setdefault(signal, {})[k] = score(seq, signal, k, group)
            cases[group][lag] = block
    early = [r for r in linked if r["offset"] == "pre"]
    coverage.update(early=len(early),
                    periods_before=sum(r["right"] < r["month"] for r in early),
                    strict=sum(r["bulletin"] < r["quote"] for r in early))
    sigmas = {k: innovations[0][k+"_sigma"] for k in (*SOURCES, "composite")}
    result = dict(sha256_lf=fingerprints(FILES), plan=P, scales=sigmas, coverage=coverage,
                  sizes=sizes, cases=cases, rows=len(linked), estimated=False)
    return result, {"innovations.csv": innovations, "linked.csv": linked}


def validate(result):
    check_hashes(result, FILES)
    require(result["plan"] == P and not result["estimated"] and
            result["sizes"] == dict(long=32, later=17, review=14, price_supported=11,
                                    joint_miss=5, price_fit=6) and result["rows"] == 110 and
            set(result["local_sha256"]) == {"innovations.csv", "linked.csv"}, "Full fixed clocks")
    settings = certificate("emp_costscale")["settings"]
    for key, field in PRIOR.items():
        close(result["scales"][key], settings[field]["sigma"], 1.e-13)
    require(set(result["cases"]) == set(result["sizes"]), "All sample subsets")
    for key, group in result["cases"].items():
        n = result["sizes"][key]
        require(set(group) == ({"0", "1", "2"} if key in ("long", "later") else
                               {"0", "1", "2", "pre"}), "Main dates versus earlier quotes")
        for lag, block in group.items():
            require(list(block) == (P["signals"][:2] if lag == "pre" else P["signals"]), "Signals")
            for s, entries in block.items():
                require(list(entries) == (P["targets"] if key in P["subsets"] else P["targets"][:-3]),
                        "No missing observations or unsupported price calls")
                for item in entries.values():
                    require(n == item["n"] >= item["valid"] >= item["inverse"] >= item["robust"] >= 0,
                            "Signed hits")
                    require(("partial" in item) == (n >= 10 and s.endswith("_change")) and
                            ("halves" in item) == (key in ("long", "review")) and
                            ("omit" in item) == (n >= 10), "Controls and sensitivity")
                    values = [item["corr"], item.get("partial"), *item.get("halves", []),
                              *(item.get("omit") or [])]
                    require(all(v is None or abs(v) <= 1.+EPS for v in values), "Correlation range")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--fx", type=Path, default=inp.FX)
    p.add_argument("--version", choices=["A", "B"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    summary, tables = run(args.study, args.version, args.books, args.fx)
    record = validate(finish(private_directory(args.dest), summary, tables))
    if args.public:
        write_json(OUT, record)
    elif OUT.exists():
        require(read(OUT) == record, "Different reconstruction")
    print(record["rows"], record["coverage"], record["local_sha256"])
