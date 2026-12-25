"""Public consistency tests; --local also checks PDF coordinates, moments and LP duals."""

import argparse
import html
import itertools
import math
import re
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import emp_ore as ore, emp_ore_data as data, emp_ore_extra as extra
from scripts.lc_evidence import emp_ore_scope as scope
from scripts.lc_evidence.record import VERIFY, check_hashes, digest, mapped, months, read, require, rows

MAIN = VERIFY / "lc_evidence_emp_ore_20261225.json"
MORE = VERIFY / "lc_evidence_emp_ore_extra_20261225.json"


def near(a, b):
    np.testing.assert_allclose(float(a), float(b), atol=1.e-8, rtol=1.e-9)


class TestOre(unittest.TestCase):
    def test_certificate(self):
        a, e = read(MAIN), read(MORE)
        check_hashes(a, ore.FILES)
        check_hashes(e, extra.DEP)
        self.assertEqual(e["upstream"], a["local_sha256"]["aligned.csv"])
        self.assertEqual(digest(data.REGISTRY, True), read(extra.ADD)["primary_lf"])
        self.assertEqual(a["coverage"], dict(conc=61, au=61, mine=44, smm_physical_t=35,
                                             smm_lce_t=29, th_sc=43, national_plan=25))
        self.assertEqual(len(a["headline"]), 96)
        self.assertTrue(all(r["omit_min"] <= r["omit_max"] and 0. <= r["ore_variance_left"] <= 1.
                            + 1.e-8 and abs(r["partial"]) <= 1. for r in a["headline"]))
        self.assertEqual([r["before_plan"] for r in e["clocks"]], [0, 0, 20])
        self.assertEqual([r["before_day"] for r in e["clocks"]], [0, 0, 20])
        self.assertEqual([r["violations"] for r in e["shape"] if r["last"] == "2026-06" and not r["stress"]],
                         [12, 4, 2, 0])
        b = {r["case"]: r for r in a["bounds"]}
        for r in b.values():
            self.assertTrue(0 < r["min_omit"] <= r["max_omit"] <= r["error"] + 1.e-9)
        self.assertTrue(b["delay3"]["error"] <= b["base"]["error"] <= b["july"]["error"])
        self.assertTrue(b["stock"]["error"] <= b["base"]["error"])
        c = e["coverage_check"]
        self.assertEqual((c["overlap"], c["equal_sc"], c["equal_mica"]), (17, 17, 0))
        for s in c["split"]:
            self.assertTrue(s["low"] <= s["min_point"] <= s["max_point"] <= s["high"])
        for source in (data.REGISTRY, scope.REGISTER):
            for x in read(source)["sources"].values():
                self.assertTrue(x["url"].startswith("https://") and len(bytes.fromhex(x["sha256"])) == 32)

    def test_breaks_and_missing(self):
        self.assertEqual(ore.LAGS, [0, 1, 2, -1])
        self.assertEqual(len(ore.sample("core", "base")), 44)
        self.assertEqual(len(ore.sample("route", "base")), 31)
        self.assertFalse(set(months("2024-12", "2025-03")).intersection(ore.sample("core", "base")))
        self.assertFalse(set(months("2023-09", "2023-12")).intersection(ore.sample("route", "base")))
        self.assertEqual(data.amount("7.60", 10000), (76000., 50.))
        self.assertEqual(data.amount("7.6", 10000), (76000., 500.))
        with self.assertRaises(ValueError):
            ore.calendar_shift("2021-07", 1)

    def test_relaxed_linear_is_not_monotonicity(self):
        x = np.array([[1.], [1.]])
        y = np.array([100., 200.])
        near(ore.bound(x, x, y, 0.)[0], 1/3)
        near(ore.bound(x, 2*x, y, 0.)[0], 0.)
        lo = np.array([[1.], [1.5]])
        c = extra.shape(lo, lo, y, ["i", "j"], 0., 0.)
        self.assertEqual(sum(t["order_violation"] for t in c), 0)
        near(max(t["gap"] for t in c), 1/7)
        with self.assertRaises(ValueError):
            ore.bound(2*x, x, y, 0.)

    def test_shared_endpoints(self):
        seq = months("2025-02", "2025-04")
        data0 = {m: dict(th_sc=30.+i, th_mica=15.+i, rate=50.-i, rate_mica=25.+i)
                 for i, m in enumerate(months("2025-01", "2025-04"))}
        z = np.column_stack([np.zeros(3), [-2., 1., 1.]])
        observed = scope.components(data0, z, seq)
        values = []
        for directions in itertools.product([-.5, .5], repeat=4):
            levels = [math.log((v["rate"] + u)/(v["rate_mica"] - u))
                      for v, u in zip(data0.values(), directions, strict=True)]
            values.append(np.dot(np.diff(levels), z[:, 1])/6)
        near(min(values), observed[1, 1])
        near(max(values), observed[1, 2])
        near(observed[0, 0], observed[1, 0] + observed[2, 0])

    def test_block_incidence(self):
        blocks = [{"2025-01", "2025-02"}, {"2025-02", "2025-03"}, {"2025-05", "2025-06"}]
        self.assertIn([2], list(scope.selections(blocks, 1)))
        self.assertIn([0], list(scope.selections(blocks, 3)))


def archive(base, panel, prior, post):
    import pdfplumber
    mines = {(r["source"], r["month"]): r for r in rows(prior / "mines.csv")}
    for key, meta in data.SOURCES.items():
        src = data.source_path(base, key)
        require(digest(src) == meta["sha256"], "Raw file changed")
        if key.lower().startswith("th"):
            with pdfplumber.open(src) as f:
                words = f.pages[meta["page"] - 1].extract_words()
                for stamp in words:
                    hit = re.fullmatch(r"(20\d\d)/(\d+)/\d+", stamp["text"])
                    if not hit:
                        continue
                    m = hit[1] + "-" + hit[2].zfill(2)
                    if (key, m) not in mines:
                        continue
                    observed = mines.pop((key, m))
                    values = [w["text"] for w in sorted(words, key=lambda w: w["x0"])
                              if w["x0"] > stamp["x0"] and abs(w["top"] - stamp["top"]) < 1.4
                              and re.fullmatch(r"\d+", w["text"])]
                    require(values[:2] == [observed["mica"], observed["sample"]], "PDF cells " + key + m)
        elif key.startswith("smm"):
            body = re.sub(r"\s+|<[^>]*>", "", html.unescape(src.read_text(encoding="utf8")))
            for m, r in panel.items():
                if r["smm_source"] == key and (m <= "2024-05" or m >= "2026-07"):
                    scale = 10000 if m > "2026-06" else 1
                    for field in ("smm_lce_t", "smm_physical_t"):
                        if r[field]:
                            value = f"{float(r[field])/scale:g}"
                            require(value in body and r["smm_issued"] in body, "SMM " + key)
    require(not mines, "Unverified TH cells")
    reports = read(scope.REGISTER)["sources"]
    for r in rows(post / "scope.csv"):
        key = r["source"]
        f = scope.location(base, key, reports[key])
        require(digest(f) == reports[key]["sha256"], "Supplement")
        with pdfplumber.open(f) as doc:
            text = doc.pages[int(r["page"]) - 1].extract_text()
        norm = re.sub(r"\s", "", text)
        for k in ("sc", "mica"):
            require(r[k]+"吨" in norm, "Recheck " + key)
        near(int(r["sc"]) - int(r["delta_sc"]), panel[r["month"]]["mine"])
        near(int(r["mica"]) - int(r["delta_mica"]), panel[r["month"]]["mine_mica"])


def independent_moments(panel, prior):
    seq = list(panel)
    def values(k):
        return np.array([float(r[k]) if r[k] else np.nan for r in panel.values()])
    def diff(v):
        return np.r_[np.nan, np.diff(np.log(v))]
    vectors = {k: diff(values(k)) for k in ("conc", "au", "lfp", "national_plan", "real10",
                                             "smm_lce_t", "smm_physical_t", "rate", "sc", "th_sc", "mine")}
    vectors.update(rel=diff(values("sc")/values("other")), th_rel=diff(values("th_sc")/values("th_other")),
                   sc6=diff(values("sc6")/values("cpi")), spot=diff(values("spot")/values("cpi")))
    for r in rows(prior / "scores.csv"):
        if r["variant"] != "base":
            continue
        g, shift = r["group"], int(r["lag"])
        if g == "new":
            dates = months("2025-06", "2026-06")
        elif g == "route":
            dates = months("2023-04", "2023-08") + months("2024-01", "2024-11") + months("2025-04", "2026-06")
        else:
            dates = months("2021-10" if g == "core" else "2023-02", "2024-11") + months("2025-04", "2025-09")
        ii = np.array([seq.index(m) for m in dates])
        mat = [vectors[r["target"]][ii], vectors[r["source"]][ii-shift]]
        if g == "new":
            mat.extend([vectors["real10"][ii], vectors["national_plan"][ii]])
        if g in ("core", "rate"):
            mat.extend([vectors["sc6"][ii-1], vectors["spot"][ii-1], vectors["lfp"][ii]])
        cov = np.cov(mat)
        precision = np.linalg.inv(cov)
        near(r["n"], len(ii))
        near(r["raw"], cov[0, 1]/math.sqrt(cov[0, 0]*cov[1, 1]))
        near(r["partial"], -precision[0, 1]/math.sqrt(precision[0, 0]*precision[1, 1]))
        if g == "core" and r["target"] == "rel" and shift >= 0:
            for record in rows(prior / "history.csv"):
                if int(record["lag"]) != shift:
                    continue
                j = dates.index(record["month"])
                train = ii < ii[j]-2
                for p, name in ((2, "controls"), (1, "extended")):
                    x = np.column_stack([np.ones(len(ii)), *mat[p:]])
                    train_x = x[train]
                    beta = np.linalg.solve(train_x.T @ train_x, train_x.T @ mat[0][train])
                    near(record[name], mat[0][j] - x[j] @ beta)


def verify_envelopes(panel, prior):
    dates = list(panel)
    for profile in read(MAIN)["bounds"]:
        k = profile["case"]
        fit = [r for r in rows(prior / "fits.csv") if r["case"] == k]
        q = np.array([float(panel[r["month"]]["th_sc"]) for r in fit])
        beta = np.array(list(map(float, fit[0]["loadings"].split("|"))))
        raw, x1, x2 = [], [], []
        for row in fit:
            i = dates.index(row["month"])
            used = dates[i-(3 if k == "delay3" else 2):i+1][::-1]
            raw.append(set(used))
            for sign, dest in ((-1, x1), (1, x2)):
                vals = [float(panel[m]["smm_lce_t"]) + sign*float(panel[m]["smm_lce_half_t"]) for m in used]
                vals.extend(float(panel[m]["mine"]) + sign*5 for m in used)
                if k == "constant":
                    vals.append(1.)
                if k == "stock":
                    vals.append(-float(panel[row["month"]]["stock_lo" if sign == 1 else "stock_hi"]))
                dest.append(vals)
        a, b = np.array(x1), np.array(x2)
        near(max(np.max((a @ beta-q-5)/q), np.max((q-5-b @ beta)/q)), profile["error"])
        # Maximize lower certificates directly. Separate code, no primal optimizer invocation.
        skips = {r["omit"]: float(r["gap"]) for r in rows(prior / "bounds.csv") if r["case"] == k}
        require(set(skips) == set.union(*raw), "Entire source-month deletion")
        for skip, expected in {**skips, "none": profile["error"]}.items():
            ix = [j for j, cells in enumerate(raw) if skip not in cells]
            h = q[ix]
            cost = np.r_[1 + 5/h, -1 + 5/h]
            stack = np.vstack([a[ix]/h[:, None], -b[ix]/h[:, None]])
            matrix = np.vstack([-stack.T, np.ones(len(cost))])
            dual = linprog(cost, A_ub=matrix, b_ub=np.r_[np.zeros(len(beta)), 1], method="highs-ipm")
            require(dual.success, "Dual failed")
            near(-dual.fun, expected)


def verify_split(panel, post):
    """Independent normal-equation regression and one-calendar-level perturbations."""
    broad = {r["month"]: r for r in rows(post / "scope.csv") if r["use"] == "dual"}
    checks = {(r["scope"], r["lag"], r["channel"]): r for r in rows(post / "split.csv")
              if r["width"] == "0"}
    dates = list(panel)
    for key in ("TH31", "TH13", "HC13"):
        base_months = (months("2023-04", "2023-08") + months("2024-01", "2024-11")
                       + months("2025-04", "2026-06") if key == "TH31" else months("2025-04", "2026-04"))
        for lag in (0, 1):
            design = []
            for t in base_months:
                q = dates.index(t)
                i, j = dates[q-lag], dates[q-lag-1]
                series = broad if key == "HC13" else panel
                a, b = ("sc", "mica") if key == "HC13" else ("mine", "mine_mica")
                ratio = float(series[i][a])/float(series[i][b]) * float(series[j][b])/float(series[j][a])
                row = [1., math.log(ratio), math.log(float(panel[i]["conc"])/float(panel[j]["conc"]))]
                if key != "TH31":
                    row.extend(math.log(float(panel[t][k])/float(panel[dates[q-1]][k]))
                               for k in ("national_plan", "real10"))
                design.append(row)
            matrix = np.array(design)
            weights = np.linalg.solve(matrix.T @ matrix, matrix.T)[1]
            idx = np.array([dates.index(m) for m in base_months])
            channels = []
            for aa, bb, units, label in (("th_sc", "th_mica", 5., "output"),
                                        ("rate", "rate_mica", .5, "rate")):
                keys = sorted(set(idx) | set(idx-1))
                levels = np.array([[float(panel[dates[k]][aa]), float(panel[dates[k]][bb])] for k in keys])
                last = [keys.index(k-1) for k in idx]
                now = [keys.index(k) for k in idx]
                def project(test):
                    lp = np.log(test[:, 0] / test[:, 1])
                    return weights @ (lp[now] - lp[last])
                center = low = high = project(levels)
                for k in range(len(keys)):
                    responses = []
                    for u in (-units, units):
                        vals = levels.copy()
                        vals[k] += np.array([u, -u])
                        responses.append(project(vals) - center)
                    low, high = low + min(responses), high + max(responses)
                channels.append((label, center, low, high))
            a, b = channels
            channels.append(("denominator", a[1]-b[1], a[2]-b[3], a[3]-b[2]))
            for name, x, lo, hi in channels:
                rec = checks.pop((key, str(lag), name))
                near(rec["min_point"], x)
                near(rec["low"], lo)
                near(rec["high"], hi)
    require(not checks, "Every projection loading")


def verify_observation_clock(panel):
    dates = list(panel)
    ids = [dates.index(t) for t in months("2024-07", "2024-12") + months("2025-04", "2026-06")]
    for k in range(3):
        visible = {"day10": 0, "plan_date": 0}
        for i in ids:
            prior = max(panel[dates[i-k-j]]["smm_issued"] for j in (0, 1))
            for name in visible:
                visible[name] += int(prior < panel[dates[i]][name][:10])
        require(set(visible.values()) == {20 if k == 2 else 0}, "Archived report clock")
    signs = []
    for t in months("2026-08", "2026-11"):
        a, b = panel[t], panel[dates[dates.index(t)-1]]
        dq = float(a["hc_sc"]) - float(b["hc_sc"])
        require(abs(dq) > 10, "Tail production direction")
        flags = []
        for j in ["smm_lce", "smm_physical"]:
            delta = float(a[j+"_t"]) - float(b[j+"_t"])
            require(abs(delta) > float(a[j+"_half_t"]) + float(b[j+"_half_t"]), "Tail resolution")
            flags.append(int(dq * delta > 0))
        signs.append(flags)
    require(np.sum(signs, axis=0).tolist() == [4, 3], "Separate HC tail")


def local(base, prior, post):
    for src, target in ((MAIN, prior), (MORE, post)):
        require(read(target / "audit.json") == read(src), "Summary mismatch")
        for name, value in read(src)["local_sha256"].items():
            require(digest(target / name) == value, "Local hash " + name)
    panel = mapped(rows(prior / "aligned.csv"), "month")
    require(list(panel) == months("2021-07", "2026-11"), "Calendar")
    gaps = [m for m, r in panel.items() if not r["smm_lce_t"] and m >= "2024-05"]
    require(gaps == ["2025-01", "2025-02"], "No disaggregation")
    archive(base, panel, prior, post)
    independent_moments(panel, prior)
    verify_envelopes(panel, prior)
    verify_split(panel, post)
    verify_observation_clock(panel)
    print("Local ore: both manifests, ore reports, main associations, conditional replay and LP duals OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--local", type=Path, nargs=3)
    opts, rest = parser.parse_known_args()
    if opts.local is None:
        unittest.main(argv=["test_lc_emp_ore", *rest])
    else:
        local(*opts.local)
