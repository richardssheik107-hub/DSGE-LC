"""#431. Accounting for price/quantity comovement on the dated #396/#429 panel."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import live_scale_decision as src
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT / "references/lc_evidence_live_comovement_20261225.json"
require(digest(DOC, True) == "1fc6de7c8e52372311b4a9535dde2ac9f1300bfb07866e96939e171b03a26b66",
        "Registered #431 design")
P = read(DOC)
OUT = VERIFY / DOC.name
CERT = {k: VERIFY/f"lc_evidence_{k}_20261225.json" for k in P["certificates"]}
FILES = [DOC, Path(__file__).resolve(), src.DOC, Path(src.__file__).resolve(),
         Path(src.ref.plan.__file__).resolve(), *CERT.values(),
         ROOT/"tests/test_lc_live_announced.py", ROOT/"tests/test_lc_live_comovement.py"]
LABELS = months("2024-07", P["targets"][1])
DATES = months(*P["targets"])
FIELDS = ["quantity", *P["observables"]]
KEYS = ["rho", *P["parts"]]
LAYERS = ["initial", "extension", "between"]
TOL = P["tolerance"]


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=TOL)


def pin():
    for k, path in CERT.items():
        require(digest(path, True) == P["certificates"][k], "Source changed: "+k)
    require(src.P["dates"] == P["targets"] and LABELS[1:] == DATES, "Date alignment")
    require(read(CERT["live_announced"])["counts"] == {"full": 23, **P["counts"]}, "Date counts")


def cuts(flags):
    """Drop scores, then drop endpoint levels. Never splice across an omission."""
    idx = np.flatnonzero(flags)
    for i in idx:
        yield "change", i, idx[idx != i]
    for i in np.unique(np.r_[idx, idx+1]):
        yield "level", i, idx[(idx != i) & (idx+1 != i)]


def scores(parts, q, obs, initial=None):
    """First column is the correlation. Remaining columns are in the same units."""
    n = len(q)
    require(n >= P["minimum"] and q.shape == (n,) and parts.shape == (n, 3)
            and len(obs) == n and obs.ndim == 2, "Complete comparison")
    same(q, parts.sum(1))
    x = np.column_stack([q, parts])
    y = np.column_stack([q, obs])
    x -= x.mean(0)
    y -= y.mean(0)
    denom = np.linalg.norm(x[:, 0])*np.linalg.norm(y, axis=0)
    require(np.isfinite(denom).all() and min(denom) > 0., "Nonconstant variables")
    def cross(a, b):
        v = (b.T@a)/denom[:, None]
        same(v[:, 0], v[:, 1:].sum(1))
        return v
    main = cross(x, y)
    same(main[:, 0], np.corrcoef(y.T)[:, 0])
    if initial is None:
        return main, None
    require(0 < initial.sum() < n, "Both phases")
    within, between = [], np.zeros_like(main)
    for keep in (initial, ~initial):
        a, b = x[keep], y[keep]
        u, v = a.mean(0, keepdims=True), b.mean(0, keepdims=True)
        within.append(cross(a-u, b-v))
        between += len(a)*cross(u, v)
    layers = np.stack([*within, between])
    same(layers.sum(0), main)
    return main, layers


def ledger(study, version):
    """Use the same monthly changes as #429 and verify #359 and #361 clocks directly."""
    pin()
    g, market, windows, *_ = src.inputs(study, version)
    root = study/"实据校核_20261225"
    def load(cert, folder, name):
        c = read(CERT[cert])
        path = root/(folder+version)
        require(c == read(path/"audit.json"), "Private input certificate")
        return rows(path/name, c["local_sha256"][name])
    forecasts = [r for r in load("live_plan", "排产", "issues.csv") if r["target"] in LABELS]
    quotes = [r for r in load("live_curve", "曲线", "strip.csv")
              if r["month"] in LABELS and int(r["rank"]) == P["rank"]]
    fixed = [r for r in load("live_curve", "曲线", "matched.csv")
             if r["month"] in DATES and int(r["rank"]) == P["rank"]]
    require([r["month"] for r in quotes] == [r["target"] for r in forecasts] == LABELS
            and len(fixed) == 46, "Complete dated tape")
    for a, b in zip(forecasts[:-1], forecasts[1:], strict=True):
        require(a["report_source"] == b["plan_source"] and a["release"] == b["forecast"]
                and b["forecast"] < b["release"] and float(a["reported"]) == float(b["prior"]),
                "Previous quantity, bulletin and stamp")
    for key, n in P["counts"].items():
        require(int(windows[key].sum()) == n, "Same sample as #396")
    early = np.array([r["forecast"][:10] < s["day"]
                      for r, s in zip(forecasts[1:], quotes[1:], strict=True)])
    initial = np.array([t <= P["earlier_end"] for t in DATES])
    for key, mask in {"early": early, "initial": early & initial, "extension": early & ~initial,
                      "clean": early & [not r["flags"] for r in forecasts[1:]]}.items():
        require(np.array_equal(mask, windows[key]), "Same mask")
    def logs(data, k):
        z = np.asarray([float(r[k]) for r in data])
        require(np.isfinite(z).all() and min(z) > 0., "Positive " + k)
        return np.log(z)
    total = logs(forecasts, "reported")
    plan = logs(forecasts, "planned")[1:]
    q = logs(quotes, "q")
    same(g, plan-total[:-1])
    parts = np.column_stack([g, total[1:]-plan, np.diff(q-total)])
    physical = np.diff(q)
    same(physical, parts.sum(1))
    day = np.diff(np.log([monthrange(*map(int, t.split("-")))[1] for t in LABELS]))
    values = {}
    inflation = np.diff(logs(quotes, "cpi"))
    for leg in ["close", "settle"]:
        links = [r for r in fixed if r["quote"] == leg]
        for r, a, b in zip(links, quotes[:-1], quotes[1:], strict=True):
            require(r["origin"] == a["month"] and r["month"] == b["month"]
                    and r["day"] == a["day"] and r["next_day"] == b["day"]
                    and r["contract"] == a["code2"] == b["code1"], "Same delivery and trading dates")
        matched = logs(quotes, leg+"1")[1:]-logs(quotes, leg+"2")[:-1]-inflation
        same(matched, [float(r["real"]) for r in links])
        values["contract_"+leg] = matched
        for spot in ["spot", "wind"]:
            price, production, inv, basis = market[spot, leg].T
            same(price, np.diff(logs(quotes, spot))-inflation)
            same(production, physical)
            same(inv, np.diff(logs(quotes, "mysteel")))
            same(price+basis-(logs(quotes, leg+"2")-logs(quotes, spot))[:-1], matched)
            values.update({spot: price, "inventory": inv, spot+"_"+leg: basis})
    obs = np.column_stack([values[key] for key in P["observables"]])
    table = []
    for i, t in enumerate(DATES):
        a, b = quotes[i:i+2]
        f = forecasts[i+1]
        table.append(dict(month=t, previous=a["month"], day=b["day"], forecast=f["forecast"],
                          release=f["release"], contract=b["code1"], calendar=day[i],
                          before_month=int(f["forecast"][:7] < t), later=int(f["release"][:10] > b["day"]),
                          warning=int(bool(f["flags"])), previous_warning=int(bool(forecasts[i]["flags"])),
                          range_warning=int(a["in_range2"] != "1" or b["in_range1"] != "1"),
                          **{k: int(windows[k][i]) for k in P["counts"]},
                          **dict(zip(P["parts"], parts[i], strict=True)),
                          **dict(zip(FIELDS, [physical[i], *obs[i]], strict=True))))
    return table, parts, physical, obs, day, windows


def summary(table, parts, q, obs, day, windows):
    daily = parts.copy()
    daily[:, 0] -= day
    groups, omitted = {}, []
    for label in P["counts"]:
        mask = windows[label]
        phase = windows["initial"][mask] if label == "early" else None
        main, layers = scores(parts[mask], q[mask], obs[mask], phase)
        per_day, _ = scores(daily[mask], (q-day)[mask], obs[mask])
        info = {k: sum(r[k] for r in table if r[label])
                for k in ("before_month", "later", "warning", "previous_warning", "range_warning")}
        info.update(n=int(mask.sum()), monthly=main.tolist(), daily=per_day.tolist())
        if layers is not None:
            info["pool"] = layers.tolist()
        checks = {"change": [], "level": []}
        for mode, j, keep in cuts(mask):
            v, _ = scores(parts[keep], q[keep], obs[keep])
            checks[mode].append(v)
            t = DATES[j] if mode == "change" else LABELS[j]
            for k, row in zip(FIELDS, v, strict=True):
                omitted.append(dict(group=label, omit=mode, month=t, n=len(keep), measure=k,
                                    **dict(zip(KEYS, row, strict=True))))
        for mode, matrix in checks.items():
            z = np.stack(matrix)
            info[mode] = dict(count=len(z), lo=z.min(0).tolist(), hi=z.max(0).tolist(),
                              negative=(z < 0).sum(0).tolist())
        groups[label] = info
    return groups, omitted


def rounded(data):
    if isinstance(data, dict):
        return {k: rounded(v) for k, v in data.items()}
    if isinstance(data, list):
        return [rounded(v) for v in data]
    return round(data, P["precision"]) if isinstance(data, float) else data


def validate(result):
    pin()
    check_hashes(result, FILES)
    require(set(result) == {"sha256_lf", "variables", "columns", "layers", "retrospective",
                            "samples", "rows", "omissions", "local_sha256"}, "No other data")
    require(result["variables"] == FIELDS and result["columns"] == KEYS and result["layers"] == LAYERS
            and list(result["samples"]) == list(P["counts"]) and result["retrospective"] is True
            and set(result["local_sha256"]) == {"changes.csv", "omit.csv"}, "Limited public schema")
    n = 0
    tol = 2.1*10**(-P["precision"])
    def matrix(x):
        z = np.asarray(x)
        require(z.shape == (len(FIELDS), len(KEYS)) and np.isfinite(z).all(), "Dimensions")
        return z
    for label, info in result["samples"].items():
        size = P["counts"][label]
        allowed = {"n", "before_month", "later", "warning", "previous_warning",
                   "range_warning", "monthly", "daily", "change", "level"}
        require(set(info) == (allowed | {"pool"} if label == "early" else allowed),
                "Aggregate data only")
        require(info["n"] == size and ("pool" in info) == (label == "early")
                and all(0 <= info[k] <= size for k in ("before_month", "later", "warning",
                                                        "previous_warning", "range_warning")), "Counts")
        for col in ("monthly", "daily"):
            a = matrix(info[col])
            require(a[0, 0] == 1 and max(abs(a[:, 0])) <= 1. and
                    max(abs(a[:, 0]-a[:, 1:].sum(1))) <= tol, "Correlation decomposition")
        if "pool" in info:
            layers = np.stack([matrix(x) for x in info["pool"]])
            require(len(layers) == 3 and np.max(abs(layers.sum(0)-matrix(info["monthly"]))) <= tol,
                    "Within and between")
        for mode in ("change", "level"):
            z = info[mode]
            require(set(z) == {"lo", "hi", "negative", "count"}, "No date-specific details")
            total = z["count"]
            n += total
            a, b, c = [matrix(z[k]) for k in ("lo", "hi", "negative")]
            require((total == size if mode == "change" else size < total <= 24)
                    and (a <= b).all() and 0 <= c.min() <= c.max() <= total, "No selection")
    require(result["rows"] == 23 and result["omissions"] == n*len(FIELDS), "Complete local record")
    return result


def run(study, version, dest):
    require(not dest.resolve().is_relative_to(ROOT), "Local archive only")
    args = ledger(study, version)
    groups, checks = summary(*args)
    record = dict(sha256_lf=fingerprints(FILES), variables=FIELDS, columns=KEYS, layers=LAYERS,
                  retrospective=True, samples=rounded(groups), rows=len(args[0]), omissions=len(checks))
    return validate(finish(private_directory(dest), record, {"changes.csv": args[0], "omit.csv": checks}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--version", choices=["A", "B"], required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--public", action="store_true")
    opt = parser.parse_args()
    value = run(opt.study, opt.version, opt.dest)
    if opt.public:
        write_json(OUT, value)
    elif OUT.exists():
        require(read(OUT) == value, "Private recomputation differs")
    print("Validated", value["rows"], value["omissions"])
