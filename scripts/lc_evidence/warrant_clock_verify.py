"""Independent current and lagged-stock replay from original dated 99qh and warehouse records."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics as st

from .record import ROOT, VERIFY, digest, doc, mapped, measurement, months, read, require, rows


def check(base, output):
    public = VERIFY/"lc_evidence_warrant_clock_20261223.json"
    require(digest(output/"audit.json", True) == digest(public, True), "Archive and published summary")
    ledger = read(public)
    private = rows(output/"clock.csv", ledger["local_sha256"]["clock.csv"])
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    gf = home/"补采_期货"
    sources = mapped(read(ROOT/"references/lc_phase1_gfex_extra_20261216.json")["files"], "name")
    def raw(name):
        require(digest(gf/name) == sources[name]["sha256"], "Raw receipt hash")
        return read(gf/name)
    total = {v["date"][:10]: v["total"] for k in [1, 2]
             for v in raw(f"99qh_lc_list_{k}.json")["data"]["list"]}
    sites = {t: r["details"]["lc"] for y in [2024, 2025] for t, r in raw(f"gh_days_{y}.json").items()}
    labels = set(ledger["audit"]["fixed"])
    spot = {v["date"]: math.log(float(v["P"])) for v in measurement(home, "daily_local.csv", "计算结果")
            if v["P"]}
    tape = rows(gf/"数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    prices = {(x["contract"], x["trade_date"]): math.log(float(x["close_price"])) for x in tape}
    days = sorted({t for _, t in prices})
    window = months("2024-01", "2025-08")
    curve = months("2024-02", "2025-09")
    far = months("2024-03", "2025-10")
    slips = []
    for label, left, last in [("all", 0, 20), ("detailed", 8, 20), ("fixed", 8, 20),
                              ("fixed_to_july", 8, 19), ("to_july", 0, 19)]:
        for lag, kind in [(1, "primary"), (2, "earlier")]:
            data = ledger["groups"][label][kind]
            for i, j in [(1, 1), (3, 3), (6, 6), (10, 10), (1, 10), (3, 6)]:
                values = defaultdict(list)
                for k in range(left, last):
                    q = [d for d in days if d.startswith(window[k])]
                    u, v = q[i-1], q[j-1]
                    t = days[days.index(u)-lag]
                    check_row = private[k*10+i-1]
                    require(check_row["day"] == u and check_row["stock_"+str(lag)] == t, "Strict timing")
                    def stock(day):
                        if label.startswith("fixed"):
                            return sum(r["today"] for r in sites[day] if r["warehouse"] in labels)
                        return total[day]
                    x, y = ["LC"+m[k][2:].replace("-", "") for m in [curve, far]]
                    values["w"].append(float(stock(t)))
                    for key, pair in [("curve", {d: prices[y, d] for d in (u, v)}), ("basis", spot)]:
                        start, end = prices[x, u]-pair[u], prices[x, v]-pair[v]
                        values[key].append(end if i == j else end-start)
                        values[key+"_initial"].append(start)
                    if i != j:
                        values["subsequent"].append(float(stock(days[days.index(v)-lag])-stock(u)))
                def scalar(row):
                    return row["raw"] if isinstance(row, dict) else row
                d = data["levels"][str(i)] if i == j else data["movements"][f"{i}-{j}"]
                for field in ["basis", "curve"]:
                    r = st.correlation(values["w"], values[field])
                    slips.append(abs(r-scalar(d[field])))
                    if i != j:
                        r = st.correlation(values[field+"_initial"], values["subsequent"])
                        slips.append(abs(r-scalar(d["following"][field]["net"])))
    require(len(slips) == 160 and max(slips) < 1.e-10, "Independent pair check")
    return len(slips), max(slips)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("--base", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    args = cmd.parse_args()
    print(*check(args.base, args.output))
