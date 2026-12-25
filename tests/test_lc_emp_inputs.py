"""Portable checks and a private reconstruction with separate workbook and QR code."""
from __future__ import annotations

import argparse
import calendar
import math
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts.lc_evidence import emp_inputs as e
from scripts.lc_evidence.record import digest, mapped, months, read, require, rows


def close(x, y, tol=1.e-9):
    np.testing.assert_allclose(x, y, rtol=1.e-10, atol=tol)


def public(v):
    require(digest(e.panel.DESIGN, True) ==
            "853f0e976d6408dbde75c9605fb3bb88a1276ebc8cccf5effe52693dbe24987f",
            "Scope changed")
    e.validate(v)
    require(v["sources"]["calendar"] == [69, 35] and v["sources"]["unmatched_fx"] == ["2020-05-09"]
            and v["sources"]["sc6_days"] == 1396 and v["sources"]["lfp_months"] == 69
            and list(v["sources"]["cost_quotes"].values()) == [711, 711], "Observed coverage")
    require(v["rows"] == {"inputs.csv": 69, "quotes.csv": 108, "links.csv": 10512,
                          "errors.csv": 7872, "scores.csv": 384}
            and all(len(bytes.fromhex(h)) == 32 for h in v["local_sha256"].values()), "Panel manifest")
    for z in v["cases"]:
        n = 68 if z["sample"] == "core" else 34
        require(z["n"] == n and z["lag_n"] == n-3, "Common dates")
        for label, length in (("full", 6), ("lags", 4), ("halves", 2), ("deletion", 2)):
            a = np.array(z[label])
            require(a.shape == (length, 2) and np.max(np.abs(a)) <= 1., "Correlation range")
        require(all(lo <= hi for lo, hi in z["deletion"]), "Deletion range")
        require(np.array(z["scored"]).shape == (2, 8), "Both delays")
        improved = True
        for r in z["scored"]:
            require(all(math.isfinite(x) for x in r)
                    and all(0 < x <= y for x, y in zip(r[:3], r[3:6], strict=True)), "Losses")
            improved &= r[1] < r[0] and r[4] < r[3] and max(r[6:]) < 0
        require(improved == ("main" in z["improved"]) and
                set(z["improved"]) <= set(e.PLAN["views"]), "Selection rule")
    for signal in ("cost_sc", "cost_mica", "cost_gap"):
        profiles = {r["quotes"]: r for r in v["costs"] if r["signal"] == signal}
        require(len(profiles) == 6, "Quote decompositions")
        for r in profiles.values():
            require(0 <= r["r2"] <= 1 and r["n"] == 34-int(r["quotes"].startswith("match_")),
                    "Matched monthly pairs")
            close(1-r["r2"], (r["residual_sd"]/r["sd"])**2, 3.e-9)
        for small, big in (("spot", "all"), ("ores", "all"), ("match_current", "match_both"),
                           ("match_lag", "match_both")):
            require(profiles[small]["r2"] <= profiles[big]["r2"], "Nested projections")


class TestInputs(unittest.TestCase):
    def test_certificate(self):
        public(read(e.OUT))

    def test_calendar(self):
        grid = list(e.event_samples(6))
        self.assertEqual([list(ids) for k, _, ids in grid if k == "drop_2"], [[0, 3, 4, 5]])
        self.assertEqual([(list(ids), list(ids-lag)) for k, lag, ids in grid if k == "timing"],
                         [([2, 3, 4], list(range(i, i+3))) for i in range(4)])
        self.assertEqual(e.controls("core", "p", "ore"), [])
        self.assertEqual(e.controls("cost", "rel", "cost_gap"), ["ore", "mica", "p"])

    def test_orthogonal(self):
        x, y, z = np.eye(3) @ np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
        close(e.association(x+z, y+z, np.column_stack((np.ones(4), z))), [.5, 0.])
        with self.assertRaises(ValueError):
            e.association(x, x, np.column_stack((np.ones(4), x)))

    def test_no_future(self):
        d = months("2020-02", "2025-09")
        r = np.random.default_rng(31415)
        data = {k: r.normal(size=len(d)) for k in ("rel", "ore", "p")}
        key = dict(sample="core", target="rel", signal="ore")
        for h in (1, 2):
            a = e.ordered_scores(data, d, h, key)[0]
            t = d.index(a["target_date"])
            alt = {k: v.copy() for k, v in data.items()}
            for v in alt.values():
                v[t-h+1:] += 40
            b = e.ordered_scores(alt, d, h, key)[0]
            self.assertEqual(a["cutoff"], d[t-h])
            self.assertNotEqual(a["actual"], b["actual"])
            self.assertEqual(a["baseline"], b["baseline"])
            self.assertEqual(a["added"], b["added"])

    def test_single_large_win_does_not_pass(self):
        raw = [dict(actual=0, added=x, baseline=y) for x, y in ((1, 9), (3, 2), (3, 2))]
        s = e.score_summary(raw)
        self.assertLess(s["added_mae"], s["baseline_mae"])
        self.assertLess(s["added_rmse"], s["baseline_rmse"])
        self.assertFalse(e.improves(s))


def source_check(table, v, books, fx):
    """Direct source cells, raw SAFE workbook, raw CPI rates, no production parser."""
    import openpyxl
    source = read(e.panel.CORE_META)["sources"]
    raw = next(r for r in read(e.panel.FX_META)["raw_checks"] if "1994_2025" in r["raw_file"])
    history = fx / Path(raw["raw_file"]).relative_to("local_only")
    require(digest(history) == raw["sha256"], "Historical parity source")
    wb = openpyxl.load_workbook(history, data_only=True, read_only=True)
    try:
        parity = {d: float(q)/100 for d, q in wb.active.iter_rows(min_row=2, max_col=2, values_only=True)
                  if "2020-01" <= d[:7] <= "2025-09"}
    finally:
        wb.close()
    require(len(parity) == len([r for r in rows(fx/"usd_cny_cfets_pbc_daily.csv")
                               if r["date"][:7] in e.panel.CALENDAR]), "FX days")
    cpi = {r["month"]: float(r["rate_pct"]) for r in rows(e.panel.NBS)
           if r["measure"] == "mom" and r["series"] == "CPI"}
    fred = mapped(rows(e.panel.FRED), "month")
    prices, plants, costs = defaultdict(list), {}, defaultdict(list)
    battery = {}
    for role, doc in source.items():
        p = books/doc["file_name"]
        require(digest(p) == v["sources"]["workbooks"][role] == doc["sha256"], "Source vintage")
        wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
        try:
            if role == "smm":
                for r in wb["SMM钴锂新能源价格"].iter_rows(min_row=4, max_col=19, values_only=True):
                    d = str(r[1])[:10]
                    if d[:7] in e.panel.CALENDAR:
                        prices[d[:7]].append((d, r[2], r[5], r[18]))
                for r in wb["SMM月度新能源金属材料产量"].iter_rows(min_row=8, max_col=13, values_only=True):
                    if (m := str(r[1])[:7]) in e.panel.CALENDAR:
                        require(m not in plants, "Duplicate output date")
                        plants[m] = r[2:8] + (r[12],)
                for d, mi, sc in wb["SMM锂冶炼利润"].iter_rows(min_row=2, max_col=3, values_only=True):
                    if (m := str(d)[:7]) in e.panel.COST:
                        for term, value in (("lepidolite", mi), ("spodumene", sc)):
                            if value is not None:
                                costs[m, term].append((str(d)[:10], value))
            else:
                for i, row in enumerate(wb["全球&中国动力电池行业装机规模-月度"].iter_rows(
                        min_row=15, max_row=51, max_col=14, values_only=True), 15):
                    if i in (26, 27, 39, 40) or not isinstance(row[1], (float, int)):
                        continue
                    for j, val in enumerate(row[2:], 1):
                        battery[role, (i-15)//13, f"{int(row[1])}-{j:02}"] = val
        finally:
            wb.close()
    def check(m):
        return [v for d, v in parity.items() if d[:7] == m]
    require([r["month"] for r in table] == months("2020-01", "2025-09"), "Original months")
    price_index = 1.
    for row in table:
        m = row["month"]
        if m != "2020-01":
            price_index *= 1+cpi[m]/100
        daily = prices[m]
        names = ["lc_output_"+s+"_t" for s in ("industrial_grade", "battery_grade", "brine",
                                              "lepidolite", "spodumene", "total")]
        expected = dict(zip(names+["lfp_t"], plants[m], strict=True))
        pairs = [s*parity[d] for d, _, s, _ in daily if d in parity]
        expected.update(days=calendar.monthrange(*map(int, m.split("-")))[1], cpi=price_index,
                        cfets=fmean(check(m)), usd_cny_fred_exchus_monthly_avg=float(fred[m]["usd_cny"]),
                        primary_t=sum(plants[m][2:5]), sc6_cny_t=fmean(pairs), sc6_matched_days=len(pairs),
                        sc6_quote_days=len(daily), lc_spot_quote_days=len(daily),
                        sc6_cif_usd_t=fmean(z[2] for z in daily), lc_spot_cny_t=fmean(z[1] for z in daily))
        for i, k in enumerate(["battery_install_gwh", "battery_install_ncm_gwh", "battery_install_lfp_gwh"]):
            expected[k] = battery["battery_new", i, m]
            close(expected[k], battery["battery_old", i, m])
        for k, val in expected.items():
            close(float(row[k]), val, 5.001e-7)
        if m not in e.panel.COST:
            require(all(x == "" for k, x in row.items() if k not in {*expected, "month"}),
                    "Missing observations must remain empty")
        else:
            close(float(row["mica_cny_t"]), fmean(t[3] for t in daily))
            for term in ("spodumene", "lepidolite"):
                pts = sorted(costs[m, term])
                k = "cost_"+term
                require(int(row[k+"_days"]) == len(pts) and row[k+"_last_date"] == pts[-1][0], "Routes")
                close(float(row[k+"_cny_t"]), fmean(x for _, x in pts))
                close(float(row[k+"_last_cny_t"]), pts[-1][1])


def independent(table, scope, view):
    rows_in = table[-(34 if scope == "cost" else 68)-1:]
    f = lambda k: np.array([float(r[k]) for r in rows_in])
    delta = lambda a: np.log(a[1:]/a[:-1])
    ratio = lambda k: delta(f(k))
    cpi = 0 if view == "nominal" else ratio("cpi")
    days = ratio("days") if view == "per_day" else 0
    sc = ratio("lc_output_spodumene_t")
    ore = ratio("sc6_cny_t")
    if view.endswith("_product"):
        ore = ratio("sc6_cif_usd_t")+ratio("cfets" if view.startswith("cfets") else "usd_cny_fred_exchus_monthly_avg")
    out = dict(rel=sc-delta(f("lc_output_lepidolite_t")+f("lc_output_brine_t")),
               sc_mica=sc-ratio("lc_output_lepidolite_t"), p=ratio("lc_spot_cny_t")-cpi,
               q=ratio("primary_t")-days, lfp=ratio("lfp_t")-days, install=ratio("battery_install_gwh")-days,
               ore=ore-cpi)
    if scope == "cost":
        suffix = ("_last" if view == "last" else "")+"_cny_t"
        out.update(cost_sc=ratio("cost_spodumene"+suffix)-cpi,
                   cost_mica=ratio("cost_lepidolite"+suffix)-cpi, mica=ratio("mica_cny_t")-cpi)
        out["cost_gap"] = out["cost_sc"]-out["cost_mica"]
    return [r["month"] for r in rows_in[1:]], out


def numeric(tables):
    keys = ("view", "sample", "target", "signal")
    links, errors, scores, quotes = (defaultdict(list) for _ in range(4))
    for name, group in (("links", links), ("errors", errors), ("scores", scores), ("quotes", quotes)):
        for row in tables[name+".csv"]:
            group[tuple(row[k] for k in keys if k in row)].append(row)
    for key, rr in links.items():
        view, scope, y, x = key
        dates, a = independent(tables["inputs.csv"], scope, view)
        n = len(dates)
        controls = [t for t in ("ore", "mica", "p") if t in a and t not in (x, y)]
        z = np.column_stack([np.ones(n), *[a[t] for t in controls]])
        dropped = set()
        for r in rr:
            k, lag = r["cut"], int(r["lag"])
            ids = np.arange(n)
            if k.startswith("drop_"):
                skip = int(k[5:])
                dropped.add(skip)
                ids = np.array([j for j in ids if skip not in (j, j+1)])
            elif k == "timing":
                ids = ids[2:-1]
            elif k == "early":
                ids = ids[:n//2]
            elif k == "late":
                ids = ids[n//2:]
            require(int(r["n"]) == len(ids), "Cut or lag sample")
            g = np.column_stack([a[x][ids-lag], a[y][ids]])
            q, _ = np.linalg.qr(z[ids-lag])
            resid = g-q@(q.T@g)
            corr = [np.corrcoef(u.T)[0, 1] for u in (g, resid)]
            close(corr, [float(r["raw"]), float(r["partial"])])
        require(dropped == set(range(n+1)), "Level deletions")
        d = np.column_stack([z, a[y], a[x]])
        for s in scores[key]:
            h = int(s["delay"])
            seq = [r for r in errors[key] if int(r["delay"]) == h]
            require([r["target_date"] for r in seq] == months(*e.PLAN["scores"][scope]), "Replay dates")
            blocks = []
            for r in seq:
                t = dates.index(r["target_date"])
                i = dates.index(r["cutoff"])
                require(t-i == h and int(r["train"]) == i-h+1, "Information delay")
                guess = []
                for width in (d.shape[1]-1, d.shape[1]):
                    q, mat = np.linalg.qr(d[:i+1-h, :width])
                    guess.append(d[i, :width] @ np.linalg.solve(mat, q.T @ a[y][h:i+1]))
                close([float(r[c]) for c in ("actual", "baseline", "added")], [a[y][t], *guess])
                blocks.append([guess[0]-a[y][t], guess[1]-a[y][t], a[y][t]])
            abs_err = np.abs(blocks)
            sq_err = abs_err**2
            for metric, arr in (("mae", abs_err), ("rmse", sq_err)):
                loss = np.mean(arr, axis=0)
                if metric == "rmse":
                    loss = np.sqrt(loss)
                close([float(s[c+"_"+metric]) for c in ("baseline", "added", "zero")], loss)
                worst = max(np.mean(np.delete(arr[:, 1]-arr[:, 0], j)) for j in range(len(arr)))
                close(float(s["max_drop_"+("mae" if metric == "mae" else "mse")+"_change"]), worst)
    for (view, term), rr in quotes.items():
        _, a = independent(tables["inputs.csv"], "cost", view)
        for r in rr:
            label = r["quotes"]
            yy = a[term]
            x = np.column_stack([a["p"], a["ore"], a["mica"]])
            if label.startswith("match"):
                yy = yy[1:]
                x = {"match_current": x[1:], "match_lag": x[:-1],
                     "match_both": np.column_stack((x[1:], x[:-1]))}[label]
            elif label == "spot":
                x = x[:, :1]
            elif label == "ores":
                x = x[:, 1:]
            q, _ = np.linalg.qr(np.column_stack((np.ones(len(yy)), x)))
            residual = yy-q@(q.T@yy)
            close([float(r[k]) for k in ("r2", "sd", "residual_sd")],
                  [1-residual.var()/yy.var(), yy.std(ddof=1), residual.std(ddof=1)])


def local(books, fx, folder):
    v = read(folder/"audit.json")
    public(v)
    if e.OUT.exists():
        require(read(e.OUT) == v, "Certificate differs from local audit")
    tabs = {name: rows(folder/name, h) for name, h in v["local_sha256"].items()}
    require({k: len(t) for k, t in tabs.items()} == v["rows"], "File coverage")
    source_check(tabs["inputs.csv"], v, books, fx)
    numeric(tabs)
    parsed = {}
    for name, tab in tabs.items():
        if name in ("links.csv", "quotes.csv", "scores.csv"):
            for row in tab:
                for k, val in row.items():
                    if k in ("k", "n", "lag", "delay"):
                        row[k] = int(val)
                    elif k not in ("sample", "signal", "target", "cut", "view", "quotes"):
                        row[k] = float(val)
        parsed[name] = tab
    require(all(v[k] == val for k, val in e.publish(parsed).items()), "Summary and source rows")
    print("Replayed original workbooks, 69 levels, 10,512 correlations and 7,872 ordered scores")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--fx", type=Path, default=e.panel.FX)
    args = p.parse_args()
    local(args.books, args.fx, args.local)
