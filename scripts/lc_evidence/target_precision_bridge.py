"""Independent re-pairing at fixed CPI, sample dates and individual contract identities."""
import argparse
from pathlib import Path
from statistics import correlation

import numpy as np

from . import target_precision as tp
from .record import (VERIFY, check_hashes, close, doc, fingerprints, finish, intake, mapped,
                     measurement, months, private_directory, read, require, rows, write_json)

SPEC = VERIFY/"lc_evidence_target_precision_bridge_scope_20261223.json"
OUT = VERIFY/"lc_evidence_target_precision_bridge_20261223.json"
FILES = [*tp.FILES, tp.OUT, SPEC, Path(__file__).resolve()]
METRICS = ["pq", "ps", "now", "gap", "rise", "output"]


def count(profile, designs):
    x = np.array([np.sign(profile[k]) for k in METRICS])
    require(np.isfinite(x).all() and np.min(abs(x)) > 0 and designs.shape[1] == len(x),
            "Defined directions")
    match = np.sign(designs) == x
    return [int(np.sum(match[:, :k].all(1))) for k in (4, 6)]


def load(base, records, parent):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    vols = intake(home, "lc_inventory.csv")
    weekly = mapped(vols, "date")
    raw = tp.tc.costs.panel(base)
    tab = mapped(raw, "month")
    fields = {z["month"]: z for z in rows(records/"monthly.csv",
                                            read(tp.tc.cm.pc.OUT)["local_sha256"]["monthly.csv"])}
    dates = months("2023-12", "2025-09")
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    bars = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    contracts = {(v["contract"], v["trade_date"]): v for v in bars}
    days = sorted({t for _, t in contracts})
    day = [[t for t in days if t[:7] == m][:10] for m in dates]
    def spot(t):
        return float(daily[t]["P"])
    nominal = np.log([[spot(t) for t in d] for d in day])
    # Match the unrounded chain in the contract archive; cross-check the printed monthly series.
    cpi = tp.tc.ec.rates.cpi()
    for m in dates:
        close(cpi[m][0], float(tab[m]["cpi"]), 2.e-10)
    price = nominal - np.log([cpi[m][0] for m in dates])[:, None]
    s = []
    for i, m in enumerate(dates[1:-1], 1):
        tag = "LC"+dates[i+1][2:].replace("-", "")
        require(tag == tab[m]["contract"] and day[i][-1] == tab[m]["quote_date"], "Contract key")
        f = []
        for t in day[i]:
            bar = contracts[tag, t]
            require(bar["expiry_rule_proxy"] == day[i+1][-1] and float(bar["volume"]) > 0,
                    "Maturity")
            f.append(np.log(float(bar["close_price"])/spot(t)))
        s.append(f)
    s = np.asarray(s)
    for k, daily_control in enumerate(parent["additional"]["rotation"]["fixed"]):
        growth = np.diff(nominal[:-1, k])
        target = nominal[2:, -1]-nominal[1:-1, k]
        close(correlation(growth, s[:, k]), daily_control["full"][0], 1.e-11)
        close(correlation(target, s[:, k]), daily_control["full"][1], 1.e-11)
    levels = dates[5:-1]
    output = [sum(float(tab[t][k+"_t"]) for k in ("sc", "mica", "salt")) for t in levels]
    relative = [float(tab[t]["mica_t"])/float(tab[t]["sc_t"]) for t in levels]
    last = [max(t for t in weekly if t[:7] == m) for m in levels]
    inventory = [float(weekly[t]["smelter_t"]) for t in last]
    other = [float(fields[t]["text"]) for t in levels]
    require(levels == months("2024-05", "2025-08"), "Overlap")
    return price, s, np.diff(np.log([output, relative, inventory, other]))


def calculate(price, s, physical, n):
    q, rel, smm, text = physical[:, :n]
    # 2024-05 is row 5 of spot and 2024-06 is row 5 of the January-origin quotes.
    output = {}
    for k in range(10):
        p = np.diff(price[5:6+n, k])
        b = s[5:5+n, k]
        origin = price[6:6+n, k]
        end = price[7:7+n, -1]
        shifted = price[7:7+n, k]
        now = correlation(p, b)
        late = correlation(b, end-origin)
        same = correlation(b, shifted-origin)
        output[str(k+1)] = dict(pq=correlation(p, q), rise=correlation(p, rel),
                                output=correlation(q, rel), common_last=correlation(p, smm),
                                monthly=correlation(p, text), now=now, future=late, gap=now-late,
                                earlier_endpoint=same, alternative_gap=now-same)
    return output


def validate(v):
    check_hashes(v, FILES)
    parent = tp.validate(read(tp.OUT))
    require(v["plan"] == read(SPEC) and v["metrics"] == METRICS and
            list(v["joint"]) == list(tp.PLAN["joint"]), "Bridge plan")
    for tag, schedule in v["joint"].items():
        z = parent["joint"][tag]
        require(list(schedule) == [str(i+1) for i in range(10)], "Sessions")
        for j, q in schedule.items():
            close(q["gap"], q["now"]-q["future"], 1.e-11)
            close(q["alternative_gap"], q["now"]-q["earlier_endpoint"], 1.e-11)
            for k in tp.PLAN["no_lead"]:
                a, b = q["matches"][k]
                require(0 <= b <= a <= tp.TOTAL, "Nested directions")
                if j == "10":
                    for fld in ["pq", "now", "future", "gap", "ps", "rise", "output"]:
                        close(q[k if fld == "ps" else fld], z["clocks"]["tenth"]["sources"][k]["fixed"][fld],
                              1.e-11)
                    close(q["earlier_endpoint"], q["future"], 1.e-11)
                    close(a, z["model"]["fixed"]["all"])
    return v


def run(base, e, source, out):
    private_directory(out)
    parent = tp.validate(read(tp.OUT))
    prices, b, physical = load(base, e/"库存口径/正式", parent)
    comparisons = rows(source/"moments.csv", parent["local_sha256"]["moments.csv"])
    v = dict(plan=read(SPEC), metrics=METRICS, sha256_lf=fingerprints(FILES), joint={})
    details = []
    for tag in tp.PLAN["joint"]:
        subset = [c for c in comparisons if c["calendar"] == tag]
        require(len({(c["name"], c["case"]) for c in subset}) == len(subset) == tp.TOTAL,
                "Archive coverage")
        mat = np.array([[float(z[t]) for t in METRICS] for z in subset])
        schedule = calculate(prices, b, physical, parent["joint"][tag]["n"])
        for session, q in schedule.items():
            q["matches"] = {}
            for k in tp.PLAN["no_lead"]:
                q["matches"][k] = count(dict(q, ps=q[k]), mat)
                details.append(dict(sample=tag, session=session, survey=k, four=q["matches"][k][0],
                                    six=q["matches"][k][1]))
        v["joint"][tag] = schedule
    return finish(out, validate(v), {"calendar.csv": details})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for field in ("base", "e", "source", "out"):
        cli.add_argument("--"+field, type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    paths = [args.base, args.e, args.source, args.out]
    if any([*paths, args.publish]):
        require(all(paths), "All paths required")
        report = run(*paths)
        if args.publish:
            write_json(OUT, report)
        print("Independent fixed-date comparison complete")
    else:
        validate(read(OUT))
        print("Public records checked without raw data")
