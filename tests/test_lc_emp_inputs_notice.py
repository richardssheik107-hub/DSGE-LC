"""Alternate return reconstruction from quote XML, raw contracts and dated plans."""
from __future__ import annotations

import argparse
import calendar
from datetime import datetime
from math import log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import emp_inputs_notice as n
from scripts.lc_evidence.record import VERIFY, digest, mapped, read, require, rows


def near(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=0., atol=2.e-9)


def public(v):
    n.validate(v)
    require(digest(n.DOC, True) == "b648040fd636e0b4f96963a6c93bec31b0130b91d73046f080b5e48872c768e1"
            and digest(n.GAP_DOC, True) == "622a844f43420ea46d7ca9b526e59959f77b7b40aecffc17701de4d6935a55ca",
            "Notice design and source exception")
    require(v["backup"] == {"overlap": 346, "different": 8} and v["adjacent_overlaps"] == 0,
            "Alternate workbook and session overlap")
    ref = read(n.PRIOR)
    for c in v["clocks"]:
        r = ref["clocks"]["all"][c["rank"]-1]
        require(c["prior"] == r["prior"] and c["both"] == r["both_legs"]
                and c["late"] == r["late"] and c["same"] == r["same_day"]
                and c["late"]+c["same"]+c["prior"] == 24, "Date masks")
    for z in v["split"]:
        near(z["main"][0], sum(z["main"][1:]))
        if z["side"] == "spot":
            w = z["cohort"] if z["cohort"] in ("early", "late") else "all"
            k = "both_legs" if z["cohort"] == "both" else "prior"
            source, = [g for g in ref["groups"] if (g["window"], g["subset"], g["unit"], g["route"], g["price"])
                       == (w, k, z["unit"], "primary", "nominal")]
            near(z["main"][0], source["ranks"][z["rank"]-1][1])
    for z in v["equal"]:
        require(z["n"] == 24-int("settle" in z["side"]), "Missing previous settlement")
    for z in v["physical"]:
        require(z["n"] == 15 and z["drops"] == 16 and z["all_levels"]["drops"] == 16+z["lag"],
                "Matched dates")
    for z in v["primary_only"]:
        require((z["n"], z["n_equal"]) == (22, 23), "Single-source sensitivity")
    for z in v["no_flags"]:
        require((z["n"], z["n_equal"]) == (21, 22), "Common no-flag dates")
    for z in v["equal"] + v["split"] + v["physical"]:
        require(np.isfinite(z["main"]).all() and np.all(np.array(z["lo"]) <= z["hi"])
                and 5 <= z["n"] <= 24, "Finite scores and deletion bounds")


class TestNotice(unittest.TestCase):
    def test_summary(self):
        public(read(n.OUT))

    def test_calendar(self):
        sessions = [f"2025-01-{k:02}" for k in (2, 3, 6, 7, 8, 9, 10)]
        for day, expected in [(7, (2, 4, "same")), (4, (1, 2, "prior")), (8, (3, 5, "late"))]:
            self.assertEqual(n.locate(sessions, f"2025-01-{day:02} 09:01", sessions[0], sessions[3]), expected)

    def test_common_denominator(self):
        seq = [dict(plan=t, pre=t, cross=0, post=-3*t, full=-2*t) for t in range(7)]
        near(n.contributions(seq, "monthly"), [-1, .5, 0, -1.5])

    def test_level_removal(self):
        panel = [dict(month=t) for t in n.DATES[:8]]
        agg = n.summarize(panel, lambda x: [len(x)], 1)
        self.assertEqual((agg["drops"], agg["lo"], agg["hi"]), (9, [6], [7]))


def original(base, book, smm):
    import openpyxl
    from tests import test_lc_quote_split as raw

    spot = raw.workbook(book)
    bars, cal = raw.futures(base)
    require(digest(smm) == read(n.historical.OUT)["sources"]["workbooks"]["smm"], "Direct SMM source")
    wb = openpyxl.load_workbook(smm, read_only=True, data_only=True)
    try:
        other = {str(a[1])[:10]: a[2] for a in wb["SMM钴锂新能源价格"].iter_rows(
            min_row=4, max_col=3, values_only=True)
            if isinstance(a[1], datetime) and "2024-05" <= str(a[1])[:7] <= "2025-09"}
    finally:
        wb.close()
    require(list(set(other)-set(spot)) == ["2024-09-30"] and len(other) == 347
            and sum(abs(other[k]-spot[k]) > 1.e-6 for k in other.keys() & spot.keys()) == 8, "SMM gap")
    spot = {**other, **spot}
    old = mapped(rows(base/"生产决策_20261220/Mysteel/monthly.csv"), "month")
    new = mapped(rows(base/"改期与市场_20261225/排产延续A/核验/monthly.csv"), "month")
    announced = {t: min((s[t] for s in (old, new) if t in s), key=lambda z: z["plan_reported"])
                 for t in n.LEVELS}
    doc = read(VERIFY/"lc_evidence_sc_feed_20261225.json")
    q = mapped(rows(base/"供给扩张_20261225/精矿A/核验/monthly.csv",
                    doc["local_sha256"]["monthly.csv"]), "month")
    info = {}
    for m, a in announced.items():
        sc, mi, br = [float(q[m][k+"_t"]) for k in ("sc", "mica", "salt")]
        d = calendar.monthrange(*map(int, m.split("-")))[1]
        info[m] = dict(primary=sc+mi+br, rel=sc/(mi+br), plan=float(a["planned_t"]), days=d,
                       release=a["plan_reported"])
    return spot, bars, cal, info


def quote_check(tables, spot, bars, cal, plans):
    from tests import test_lc_quote_split as raw

    sessions = sorted(t for block in cal.values() for t in block)
    for name, size in (("segments", 360), ("adjacent", 120)):
        packet = tables[name+".csv"]
        require(len({(a["month"], a.get("rank"), a["side"]) for a in packet}) == len(packet) == size,
                "Complete quote panel")
        for r in packet:
            t, side = r["month"], r["side"]
            code = raw.lc(raw.shift(t, 1))
            now, before = plans[t], plans[raw.shift(t, -1)]
            growth = log(now["plan"]/before["plan"])
            near([r["plan"], r["day_plan"]], [growth, growth-log(now["days"]/before["days"])])
            d = datetime.fromisoformat(now["release"]).date().isoformat()
            a = [s for s in sessions if s < d]
            b = [s for s in sessions if s > d]
            require((r["L"], r["R"], r["stamp"], r["contract"], r["backup"]) ==
                    (a[-1], b[0], now["release"], code, str(t == "2024-10")), "Event anchors")

            def level(day):
                s = spot[day]
                if side == "spot":
                    return s
                k = "s" if "settle" in side else "c"
                f = float(bars[code, day][k])
                return f/s if side.startswith("basis_") else f

            def move(p, q):
                return log(level(q)/level(p))

            if name == "adjacent":
                dates = [a[-4], a[-1], b[0], b[3]]
                require(r["before"] == dates[0] and r["after"] == dates[-1], "Equal windows")
                if min(map(level, dates)) == 0:
                    require(r["valid_pair"] == "False" and r["pre3"] == r["post3"] == ""
                            and (code, dates[0]) == ("LC2411", "2024-09-25"), "Zero settlement")
                else:
                    require(r["valid_pair"] == "True", "Availability")
                    near([r["pre3"], r["post3"]], [move(*dates[:2]), move(*dates[2:])])
            else:
                rank = int(r["rank"])
                l, u = (cal[k][rank-1] for k in (raw.shift(t, -1), t))
                order = "prior" if d < u else "late" if d > u else "same"
                require(l == r["previous"] and u == r["current"] and r["order"] == order and
                        str(before["release"][:10] < l and d < u) == r["both"], "Endpoint dates")
                near(r["full"], move(l, u))
                dates = [l, u]
                if d < u:
                    dates = [l, a[-1], b[0], u]
                    near([r["pre"], r["cross"], r["post"]], [move(q, s) for q, s in zip(dates, dates[1:])])
                    near([r[k+"_steps"] for k in n.PLAN["terms"]], np.diff([sessions.index(q) for q in dates]))
                else:
                    require(all(r[k] == "" for k in n.PLAN["terms"]), "Tie or late post")
            flagged = [s for s in set(dates) if not float(bars[code, s]["l"])
                       <= float(bars[code, s]["s"]) <= float(bars[code, s]["h"])]
            require("|".join(sorted(flagged)) == r["flags"], "Range flags")


def input_check(tables, archive, plans):
    from tests import test_lc_quote_split as raw

    data = mapped(rows(archive/"inputs.csv", read(n.historical.OUT)["local_sha256"]["inputs.csv"]), "month")
    require(len(tables["inputs.csv"]) == 45, "Common level pairs")
    for r in tables["inputs.csv"]:
        t = r["month"]
        h = int(r["lag"])
        l = str(np.datetime64(t, "M")-h)
        o = raw.shift(l, -1)
        require(l == r["newer"] and o == r["older"] and plans[t]["release"] == r["release"]
                and str(l < r["release"][:7]) == r["completed"], "Completed calendar month")
        d = [data[k] for k in (o, l)]
        values = [float(np.diff(np.log([float(a[k]) for a in d]))[0])
                  for k in ("lc_spot_cny_t", "sc6_cny_t", "cost_spodumene_cny_t", "cost_lepidolite_cny_t")]
        near([r["p"], r["ore"], r["cost_sc"], r["cost_gap"]], [*values[:3], values[2]-values[3]])
        a, b = plans[raw.shift(t, -1)], plans[t]
        for key in ("primary", "rel", "plan"):
            near(r[key], log(b[key])-log(a[key]))
            if key != "rel":
                near(r[key+"_daily"], log(b[key]/b["days"])-log(a[key]/a["days"]))


def numeric(tables, v):
    """Use sample covariances and precision matrices. No production regression calls."""
    def calculate(z, recs):
        def col(k):
            return np.array([float(r[k]) for r in recs])
        day = z["unit"] == "daily"
        if "target" not in z:
            g = col("day_plan" if day else "plan")
            if "rank" not in z:
                return np.array([np.corrcoef(g, col(k))[0, 1] for k in ("pre3", "post3")])
            block = np.stack([g, col("full"), col("pre"), col("cross"), col("post")])
            cov = np.cov(block)
            return cov[0, 1:]/np.sqrt(cov[0, 0]*cov[1, 1])
        term = z["signal"]
        x = col("plan_daily" if term == "plan" and day else term)
        y = col("primary_daily" if z["target"] == "primary" and day else z["target"])
        w = col("ore") if term == "plan" else col("plan_daily" if day else "plan")
        out = []
        for width in (2, 3, 4):
            precision = np.linalg.inv(np.cov([x, y, col("p"), w][:width]))
            out.append(-precision[0, 1]/np.sqrt(precision[0, 0]*precision[1, 1]))
        return np.array(out)

    for code in ("split", "equal", "physical"):
        for z in v[code]:
            if code == "physical":
                group = [r for r in tables["inputs.csv"] if int(r["lag"]) == z["lag"]]
            elif code == "equal":
                group = [r for r in tables["adjacent.csv"] if r["side"] == z["side"]
                         and r["valid_pair"] == "True"]
            else:
                group = [r for r in tables["segments.csv"] if r["side"] == z["side"] and
                         int(r["rank"]) == z["rank"] and r["order"] == "prior"]
                if z["cohort"] == "both":
                    group = [r for r in group if r["both"] == "True"]
                if z["cohort"] == "early":
                    group = [r for r in group if r["month"] < "2025-09"]
                if z["cohort"] == "late":
                    group = [r for r in group if r["month"] >= "2025-09"]
            require(len(group) == z["n"], "Number of release pairs")
            near(z["main"], calculate(z, group))
            deleted = []
            for t in n.LEVELS:
                subset = [a for a in group if t not in (a["month"], str(np.datetime64(a["month"])-1))]
                if 5 <= len(subset) < len(group):
                    deleted.append(calculate(z, subset))
            require(len(deleted) == z["drops"], "Shared source months")
            near(z["lo"], np.min(deleted, axis=0))
            near(z["hi"], np.max(deleted, axis=0))
            if code == "physical":
                all_cuts = []
                for t in np.arange(np.datetime64("2024-04"), np.datetime64("2025-10")):
                    subset = [a for a in group if int(np.datetime64(a["month"])-t)
                              not in (0, 1, z["lag"], z["lag"]+1)]
                    if len(subset) < 15:
                        all_cuts.append(calculate(z, subset))
                require(len(all_cuts) == z["all_levels"]["drops"], "Lagged input deletions")
                near(z["all_levels"]["lo"], np.min(all_cuts, axis=0))
                near(z["all_levels"]["hi"], np.max(all_cuts, axis=0))
    for rule in ("primary_only", "no_flags"):
        excluded = ["2024-10"] if rule == "primary_only" else ["2024-10", "2025-08"]
        for z in v[rule]:
            a = [r for r in tables["adjacent.csv"] if r["side"] == z["side"] and r["month"] not in excluded]
            b = [r for r in tables["segments.csv"] if r["side"] == z["side"] and r["month"] not in excluded
                 and r["rank"] == "10" and r["order"] == "prior"]
            near(z["equal"], calculate(z, a))
            near(z["split"], calculate(dict(z, rank=10), b))


def local(base, book, smm, archive, output):
    v = read(output/"audit.json")
    public(v)
    if n.OUT.exists():
        require(read(n.OUT) == v, "Market audit differs")
    tables = {k: rows(output/k, h) for k, h in v["local_sha256"].items()}
    spot, bars, calendar_, plans = original(base, book, smm)
    quote_check(tables, spot, bars, calendar_, plans)
    input_check(tables, archive, plans)
    numeric(tables, v)
    print("Verified 360 rank moves, 120 three-session records, 45 timing pairs and all deletion summaries")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "book", "smm", "inputs", "local"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    local(args.base, args.book, args.smm, args.inputs, args.local)
