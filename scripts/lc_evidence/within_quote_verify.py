"""Independent replay of the nominal covariance identities using Python statistics."""
import argparse
import math
from pathlib import Path
import statistics as stats

from .record import VERIFY, digest, doc, measurement, months, read, require, rows


def replay(base, output):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    path = output/"audit.json"
    require(digest(path, True) == digest(VERIFY/"lc_evidence_within_quote_20261223.json", True),
            "Public record differs from replay")
    book = read(path)
    saved = rows(output/"sessions.csv", book["local_sha256"]["sessions.csv"])
    market = rows(home/"补采_期货/数据表/market.csv", read(doc("gfex_extra"))["local_sha256"]["market.csv"])
    prices = {r["date"]: math.log(float(r["P"])) for r in measurement(home, "daily_local.csv", "计算结果")
              if r["P"]}
    sessions = sorted({v["trade_date"] for v in market})
    stamps = months("2023-12", "2025-09")
    days = {i: [d for d in sessions if d[:7] == i][:10] for i in stamps}
    p = [[prices[d] for d in days[i]] for i in stamps]
    f = []
    for k, t in enumerate(stamps[1:-1], 1):
        c = "LC"+stamps[k+1][2:].replace("-", "")
        hist = {row["trade_date"]: math.log(float(row["close_price"])) for row in market
                if row["contract"] == c}
        f.append([hist[d] for d in days[t]])
        for j, day in enumerate(days[t]):
            a = saved[(k-1)*10+j]
            require(a["day"] == day and a["target"] == c and
                    math.isclose(float(a["log_spot"]), prices[day], abs_tol=1.e-13, rel_tol=0.),
                    "Session identity")
    gaps = []
    for tag, lo in [("full", 0), ("strict", 3), ("joint", 5)]:
        v = book["panels"][tag]
        require(v["primary"]["n"] == 20-lo, "Support")
        for design, stop in [(v["primary"], 20), (v["through_july"]["test"], 19)]:
            ix = range(lo, stop)
            for title, record in design["spans"].items():
                a, b = [int(i)-1 for i in title.split("-")]
                g = [p[i+1][a]-p[i][a] for i in ix]
                h = [p[i+1][b]-p[i][b] for i in ix]
                x = [f[i][a]-p[i+1][a] for i in ix]
                y = [f[i][b]-p[i+1][b] for i in ix]
                dy = [j-i for i, j in zip(x, y, strict=True)]
                dg = [j-i for i, j in zip(g, h, strict=True)]
                scale = stats.stdev(h)*stats.stdev(y)
                corr = stats.correlation(g, x)
                values = dict(initial=corr, reprice=stats.covariance(g, dy)/scale,
                              window=stats.covariance(dg, x)/scale,
                              interaction=stats.covariance(dg, dy)/scale,
                              rescale=stats.covariance(g, x)/scale-corr, ending=stats.correlation(h, y))
                gaps.extend(abs(u-record[k]) for k, u in values.items())
        for key, stop in [("full", 20), ("through_july", 19)]:
            df = [f[i][5]-f[i][2] for i in range(lo, stop)]
            dp = [p[i+1][6]-p[i+1][5] for i in range(lo, stop)]
            gaps.append(abs(stats.correlation(df, dp)-v["continuation"][key]["df_next"]))
    require(len(gaps) == 348 and all(x < 1.e-11 for x in gaps), "Independent identity")
    return len(gaps), max(gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(*replay(args.base, args.output))
