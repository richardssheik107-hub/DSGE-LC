"""Independent private-file check using calendar comparisons and direct endpoint sets."""
import argparse
from calendar import monthrange
from math import isclose, log
from pathlib import Path

from .record import VERIFY, audit, digest, mapped, measurement, read, require, rows


def verify(home, out):
    manifest = read(VERIFY / "lc_evidence_phase1_20261217.json")
    require(read(out / "audit.json") == manifest, "Public and local receipts differ")
    for name, h in manifest["local_sha256"].items():
        require(digest(out / name) == h, f"Changed export {name}")
        require(len(rows(out / name)) == manifest["private_rows"][name], f"Row count {name}")
    base = home / "实证准备_20261216"
    def load(key, folder, name):
        return mapped(rows(base / folder / name, read(audit(key))["local_sha256"][name]), "month")

    levels = load("cost", "01_投入成本", "五项水平.csv")
    raw = load("clock", "23_信息时点与口径复核", "月度信息及口径.csv")
    vintages = mapped(rows(out / "产量版本.csv"), "month")
    dates = sorted(levels)
    quotes = rows(out / "待核同日报价.csv")
    cuts = rows(out / "信息截止.csv")
    hist = measurement(home, "开工率版本.csv")
    for r in cuts:
        m = r["month"]
        end = monthrange(*map(int, m.split("-")))[1]
        day = r["day"] if r["scenario"] != "month_end" else f"{m}-{end:02}"
        require(day == r["cutoff"], "Wrong cutoff")
        i = dates.index(m)
        require(i >= 4, "Not enough historical months")

        def see(stamp):
            return bool(stamp) and (stamp < day or (stamp == day and r["scenario"] != "quote"))

        def eligible(k):
            return bool(levels[k]["sichuan5"]) and all(see(d) for d in (
                levels[k]["published"], raw[k]["P"], raw[k]["caustic"]))

        for lag in range(4):
            k = i - lag
            require(str(eligible(dates[k])) == r[f"M{lag}_possible"], "Input clock")
            change = all(eligible(t) for t in dates[k-1:k+1])
            require(str(change) == r[f"dM{lag}_possible"], "Consecutive input clock")
        prev = dates[i-1]
        for key, k in [("current_route", m), ("prev_route", prev)]:
            shown = any(h["month"] == k and h["reliable_pair"] == "True" and see(h["report"]) for h in hist)
            require(str(shown) == r[key], "Survey clock")
        prior = see(vintages[prev]["published_at"][:10])
        require(str(prior) == r["prev_growth"], "Prior growth")
        require(str(prior and bool(vintages[prev]["first_t"])) == r["prev_level"], "Prior quantity")
        require(str(day < vintages[m]["published_at"][:10]) == r["target_unreleased"], "Outcome clock")

    for r, target, q in zip(rows(out / "已发布前值.csv"), rows(out / "首报目标.csv"), quotes, strict=True):
        m = target["month"]
        prev = vintages[dates[dates.index(m)-1]]
        require(r["month"] == m == q["month"], "Three-file index")
        require(r["prior_stamp"][:10] < q["day"] < target["published_at"][:10], "Look-ahead")
        require((r["prior_t"], r["prior_mom_pct"]) == (prev["first_t"], prev["first_mom_pct"]), "Prior pair")
        for field in ("first_t", "first_mom_pct", "published_at"):
            require(target[field] == vintages[m][field], "Target differs")
        for field in ("close", "settle"):
            lx = log(float(raw[m][field])) - log(float(raw[m]["day_P"]))
            require(isclose(float(q["log_ratio_"+field]), lx, abs_tol=1e-12), "Log basis")
    masks = rows(out / "工艺与投入窗口.csv")
    route = mapped(measurement(home, "开工与产量.csv"), "month")
    for i, r in enumerate(masks):
        m = r["month"]
        require(m == dates[i], "Window index")
        for lag in range(4):
            ok = (i >= lag+1 and all(levels[t]["sichuan5"] for t in dates[i-lag-1:i+1])
                  and all(route[t]["sc_t"] and route[t]["sc_pct"] for t in dates[i-1:i+1]))
            require(str(ok) == r[f"through_{lag}"], "Input endpoints")
            require(str(ok and bool(raw[m]["B"])) == r[f"through_{lag}_B"], "Quote restriction")
    print(f"Verified {len(cuts)} cutoff rows, {len(quotes)} targets, {len(masks)} monthly windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.home, args.out)
