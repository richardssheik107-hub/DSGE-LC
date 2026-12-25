"""#390. Ex-post monthly inputs for a historical conditional check. No forecasts."""
import argparse
from datetime import date
from math import fsum, isfinite, log, sqrt
from pathlib import Path

from .record import (ROOT, VERIFY, close, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

PLAN = ROOT / "references/lc_evidence_live_replay_data_20261225.json"
require(digest(PLAN, True) == "96146390826d3221c1fd63dfebcbcce4506c7abfb05bb326cb8f724fd99aa909",
        "Review design changed")
P = read(PLAN)
OUT = VERIFY / PLAN.name
CERT = {k: VERIFY/f"lc_evidence_{k}_20261225.json" for k in P["certificates"]}
ANCHOR = ROOT / "references/lc_evidence_emp_anchor_20261225.json"
INPUT = ROOT / "references/lc_evidence_emp_calendar_20261225.json"
FILES = [PLAN, Path(__file__).resolve(), *CERT.values(), ANCHOR, INPUT]
WINDOW = months(*P["window"])
FIELDS = tuple(P["fields"])
TEXT = ("month", "day", "label", "code1", "code2")
INTEGER = ("rank", "in_range1", "in_range2")
MARKET = ("month rank day label code1 code2 spot q cpi wind close1 close2 settle1 settle2 "
          "in_range1 in_range2 U D O T A R W V I").split()


def certificate(key):
    require(digest(CERT[key], True) == P["certificates"][key], "Prior certificate "+key)
    return read(CERT[key])


def source(study, second=False):
    study = Path(study)
    base = study/"实据校核_20261225"
    run = study/"真实校准_20261225"
    roots = {"live_split": base/("两端C" if second else "两端A"),
             "live_demand": base/("需求B" if second else "需求A"),
             "emp_costscale": run/("成本幅度复核" if second else "成本幅度A")}
    files = {"live_split": "levels.csv", "live_demand": "residuals.csv",
             "emp_costscale": "scales.csv"}
    result = []
    for key, name in files.items():
        c = certificate(key)
        require(read(roots[key]/"audit.json") == c, "Wrong version "+key)
        result.append(rows(roots[key]/name, c["local_sha256"][name]))
    return result


def training(field):
    p = P["cost" if field == "composite" else "demand"]
    first = p["battery_pre" if field == "battery" else "pre"]
    return months(first, p["end"])


def residuals(demand, costs):
    table = {}
    for name in FIELDS:
        pre = training(name)
        if name == "composite":
            seq = [r for r in costs if r["field"] == name]
            value, split = "innovation", "train"
        else:
            seq = [r for r in demand if r["name"] == name and r["mode"] == "calendar"
                   and r["start"] == pre[0]]
            value, split = "residual", "pre"
        require([r["month"] for r in seq] == pre[1:]+WINDOW, "Continuous lagged rows "+name)
        require([int(r[split]) for r in seq] == [1]*(len(pre)-1)+[0]*17,
                "Wrong coefficient boundary "+name)
        table[name] = {r["month"]: float(r[value]) for r in seq}
        require(all(isfinite(x) for x in table[name].values()), "Nonfinite residual")
    return table


def combine(levels, signals):
    selected = [z for z in levels if int(z["rank"]) == P["rank"]]
    require([z["month"] for z in selected] == WINDOW, "Original 17 dates and rank")
    contracts = months("2024-06", "2025-11")
    panel_rows = []
    for i, z in enumerate(selected):
        require(list(z) == MARKET, "Unchanged market columns")
        r = {k: z[k] if k in TEXT else int(z[k]) if k in INTEGER else float(z[k]) for k in MARKET}
        t = r["month"]
        require(r["day"][:7] == r["label"][:7] == t and
                date.fromisoformat(r["day"]) < date.fromisoformat(r["label"]), "Mixed clocks")
        require(all(r["code"+str(j+1)] == "LC"+contracts[i+j][2:].replace("-", "")
                    for j in (0, 1)), "Adjacent maturities")
        require(all(isfinite(r[k]) and r[k] > 0 for k in MARKET if k not in TEXT+INTEGER),
                "Positive levels")
        close(r["T"], r["U"]+r["D"])
        close(r["A"], r["T"]+r["O"])
        r.update({k: signals[k][t] for k in FIELDS})
        panel_rows.append(r)
    return panel_rows


def panel(study):
    """Return 17 new dictionaries with intact #363 rank-10 levels plus five raw log residuals.

    study is the authorized study root, not the repository, the 344 run or the 363 folder.
    The ex-post proxy values are not available to the trader at the quote timestamp.
    No raw workbook parsing or writes are needed for this accessor.
    """
    levels, demand, cost = source(study)
    return combine(levels, residuals(demand, cost))


def filter_signal(y, labels, n, rho, calendar):
    """Rebuild the left-fitted residual using QR and 12 month intercepts (no global intercept)."""
    import numpy as np

    require(n > 1 and len(y) == len(labels) > n and
            months(labels[0], labels[-1]) == labels, "Continuous observations")
    y = np.asarray(y, dtype=float)
    require(np.isfinite(y).all(), "Missing signal")
    u = y[1:]-rho*y[:-1]
    if not calendar:
        return u-fsum(u[:n-1])/(n-1), u
    # A different basis for the same set of pre-window deterministic controls as 367.
    seasonal = np.eye(12)[[int(t[5:])-1 for t in labels]]
    design = np.column_stack([seasonal, (np.arange(len(labels))-(n-1))/12])
    z = design[1:]-rho*design[:-1]
    q, r = np.linalg.qr(z[:n-1], mode="reduced")
    require(r.shape == (13, 13) and np.linalg.matrix_rank(r) == 13 and n-1 > 13, "Calendar rank")
    coef = np.linalg.solve(r, q.T@u[:n-1])
    return u-z@coef, u


def prices(study):
    meta = certificate("emp_costscale")["sha256_lf"]
    for src in (INPUT, ANCHOR):
        require(meta[src.relative_to(ROOT).as_posix()] == digest(src, True), "Trade weights or cost source")
    path, sha, first, last = read(INPUT)["tables"]["inputs"]
    data = rows(study/"真实校准_20261225"/path, sha)
    require([z["month"] for z in data] == months(first, last), "Cost source coverage")
    return mapped(data, "month")


def demand_level(z, key):
    if key == "total_install":
        return log(z["total"])-log(z["days"])
    if key == "battery":
        a, b, c, d = (z[f] for f in ("lfpgwh", "ncmgwh", "blfp", "bncm"))
    else:
        code = key[-3:]
        a, b, c, d = z["lfp"], z["n"+code], z["plfp"], z["p"+code]
    return log(a)-log(b)+P["demand"]["epsilon"]*(log(c)-log(d))


def cost_level(row, weights):
    sc, mica = (float(row["cost_"+k+"_cny_t"]) for k in ("spodumene", "lepidolite"))
    require(min(sc, mica, *weights) > 0., "Non-positive cost input")
    return log(sc*weights[0]+mica*weights[1])-log(sum(weights))-log(float(row["cpi"]))


def beyond(x, split):
    pre, late = x[:split], x[split:]
    return sum(int(v < min(pre) or v > max(pre)) for v in late)


def rebuild_market(tape, study):
    from . import live_split_audit as market
    ref = read(market.OUT)
    require(ref["sha256_lf"] == fingerprints(market.FILES), "363 independent archive")
    records = market.reconstruct(study)[10]
    peak = 0.
    for a, b in zip(tape, records, strict=True):
        require(set(b) == set(MARKET), "Original market fields")
        for k in MARKET:
            if k in TEXT+INTEGER:
                require(a[k] == b[k], "Wrong market date, contract or flag")
            else:
                peak = max(peak, abs(a[k]-b[k]))
    require(peak <= P["max_abs_error"], "Recomputed market observation")
    return peak


def check(study, books, repeat=False):
    from . import live_demand as demand
    from . import live_split_audit as market

    levels, demand_rows, cost_rows = source(study, repeat)
    archived = residuals(demand_rows, cost_rows)
    tape = combine(levels, archived)
    require(tape == panel(study), "Second source generation differs")
    peak = rebuild_market(tape, study)
    dem = certificate("live_demand")
    require(dem["sha256_lf"] == fingerprints(demand.FILES), "Demand inputs")
    original, days = demand.source_data(books)
    quantities, cost = mapped(original, "month"), prices(study)
    weights = read(ANCHOR)["shares"][:2]
    scale = dict(dem["scales"], composite=certificate("emp_costscale")["settings"]["composite"]["sigma"])
    outputs, error_rows = {}, []
    for field in FIELDS:
        history = training(field)
        labels = history+WINDOW
        n = len(history)
        if field == "composite":
            y = [cost_level(cost[t], weights) for t in labels]
            errors, raw = filter_signal(y, labels, n, P["cost"]["rho"], False)
        else:
            y = [demand_level(quantities[t], field) for t in labels]
            errors, raw = filter_signal(y, labels, n, P["demand"]["rho"], True)
        diff = []
        for t, e in zip(labels[1:], errors, strict=True):
            delta = float(abs(archived[field][t]-e))
            diff.append(delta)
            error_rows.append(dict(field=field, month=t, prior=int(t < WINDOW[0]),
                                   original=archived[field][t], reconstructed=float(e), difference=delta))
        require(max(diff) <= P["max_abs_error"], "Left-only reconstruction "+field)
        pre, review = errors[:n-1], errors[n-1:]
        require(len(review) == 17 and len(pre) == n-1, "Training boundary")
        amplitude = scale[field]
        rms = sqrt(fsum(review*review)/len(review))
        if field == "composite":
            profile = certificate("emp_costscale")["settings"]["composite"]
            close(rms, profile["later_rms"], 1e-10)
            close(amplitude, sqrt(fsum(pre*pre)/(len(pre)-1)), 1e-10)
        else:
            profile, = [z for z in dem["comparisons"] if z["name"] == field and
                        z["start"] == history[0] and z["mode"] == "calendar"]
            close(rms, profile["review_rms"], 1e-10)
            close(amplitude, profile["sigma"], 1e-10)
        outputs[field] = dict(pre_levels=n, pre_differences=n-1, late=len(review),
                              level_outside=beyond(y, n), filtered_outside=beyond(raw, n-1),
                              residual_outside=beyond(errors, n-1),
                              above_scale=int((abs(review) > amplitude).sum()),
                              above_pre_absolute_max=int((abs(review) > max(abs(pre))).sum()),
                              rms=rms, max_error=max(diff))
    lag, coverage = [], {}
    for z in tape:
        lag.append((date.fromisoformat(z["label"])-date.fromisoformat(z["day"])).days)
        close(z["cpi"], float(cost[z["month"]]["cpi"]), 1e-10)
    for k in ("material", "cell", "spodumene", "lepidolite"):
        lengths, after = [], []
        for z in tape:
            t = z["month"]
            if k in ("material", "cell"):
                observations = [r["date"] for r in days if r["series"] == k and r["date"][:7] == t]
                n, end = len(observations), max(observations)
            else:
                n = int(cost[t]["cost_"+k+"_days"])
                end = cost[t]["cost_"+k+"_last_date"]
            require(end[:7] == t and n > 0, "Source-month mismatch")
            lengths.append(n)
            after.append((date.fromisoformat(end)-date.fromisoformat(z["day"])).days)
        coverage[k] = dict(quote_days=[min(lengths), max(lengths)],
                           later_than_quote=sum(v > 0 for v in after), last_quote_gap=[min(after), max(after)])
    files = list(dict.fromkeys([*FILES, *demand.FILES, *market.FILES, market.OUT]))
    result = dict(id=390, sha256_lf=fingerprints(files), review=list(P["window"]), rows=len(tape),
                  fields=MARKET+list(FIELDS), clock=coverage, profiles=outputs,
                  label_gap=[min(lag), max(lag)], spot_maturity_rows=2*len(tape),
                  off_range=sum(1-z[k] for z in tape for k in ("in_range1", "in_range2")),
                  market_error=peak, replay_only=True)
    return result, {"panel.csv": tape, "crosscheck.csv": error_rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    result, tables = check(a.study, a.books, a.repeat)
    cert = finish(private_directory(a.out), result, tables)
    if a.public:
        write_json(OUT, cert)
    else:
        require(read(OUT) == cert, "Replication differs")
    print(cert["rows"], len(cert["fields"]), cert["market_error"],
          max(z["max_error"] for z in cert["profiles"].values()))


if __name__ == "__main__":
    main()
