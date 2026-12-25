"""Public algebra checks plus an authorized recheck without using the production equations."""

import argparse
import itertools
import math
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import rankdata

from scripts.lc_evidence import emp216_grade as study
from scripts.lc_evidence.record import check_hashes, digest, mapped, months, read, require, rows


def near(x, y, tolerance=1.e-8):
    require(np.max(np.abs(np.asarray(x, float)-np.asarray(y, float))) <= tolerance, "Independent recheck")


def independent(a):
    """Partial correlation from inverse centered cross-products. Also accepts a batch."""
    b = a - a.mean(axis=-2, keepdims=True)
    p = np.linalg.inv(np.swapaxes(b, -2, -1) @ b)
    return -p[..., 0, 1]/np.sqrt(p[..., 0, 0]*p[..., 1, 1])


def shrink(a):
    b = a - a.mean(axis=0)
    z = b[:, 2:]
    e = b[:, :2] - z @ np.linalg.solve(z.T @ z, z.T @ b[:, :2])
    return e, np.sqrt((e[:, 0] @ e[:, 0]) * (e[:, 1] @ e[:, 1]))


def lp(bounds, objective):
    n = len(bounds)//3
    matrix = np.kron(np.eye(n), np.array([1., -1., -1.]))
    solution = linprog(objective, A_eq=matrix, b_eq=np.zeros(n), bounds=bounds, method="highs")
    require(solution.status in (0, 2), "Unexpected LP status")
    return solution.fun


class TestGrade(unittest.TestCase):
    def test_certificate(self):
        cert = read(study.OUT)
        check_hashes(cert, study.FILES)
        for before, after, key in [(study.panel.DESIGN, study.ADD, "main_design"),
                                   (study.ADD, study.switch.DESIGN, "axes_lf"),
                                   (study.switch.DESIGN, study.load.DESIGN, "switch_lf")]:
            self.assertEqual(digest(before, True), read(after)[key])
        self.assertEqual(cert["n"], dict(prices=1170, production=78, main=168, omit=12432, checks=741,
                                         extra=30, load=58))
        self.assertEqual(len(cert["local_sha256"]), 7)
        for row in cert["main"]:
            self.assertEqual(row["n"], len(months(*study.an.W[row["period"]])))
            self.assertTrue(0 <= row["extra_r2"] <= 1-row["base_r2"]+1.e-6)
            self.assertTrue(row["y_lo"] <= row["partial"] <= row["y_hi"])
        self.assertEqual(cert["extra_direction"], dict(th=-1, hc=-1))
        for v in cert["post_hoc"].values():
            self.assertTrue(v["by_date"]["bound_lo"] > 0)
            p = v["primary"]
            near(p["from_smelt"]+p["minus_sc"], p["partial"])
            near(p["from_d"]+p["minus_b"], p["prior_to_common"])
        for month in ("compatible", "compatible_june"):
            self.assertEqual(cert["load_checks"]["0.12"][month]["missing_identity"], 1)
            for treatment in ("primary", "no_total"):
                v = cert["load_checks"]["0.5"][month][treatment]
                self.assertTrue(v["joint_difference"][0] > 0)
                self.assertTrue(v["joint_k"][0] < 0 < v["joint_k"][1])
                self.assertTrue(v["by_day"]["joint_difference"]["min_low"] < 0)
                self.assertTrue(v["by_day"]["quantity_all_weights"]["lower"] > 0)

    def test_price_pairs(self):
        f = study.panel.price_pair
        x = {"a": 1., "b": 12.}
        y = {"b": 3., "c": 100.}
        allowed = {"a", "b", "c"}
        self.assertIsNone(f(x, y, {"a", "c"}, 1.)["spread"])
        b = {k: {"b": v} for k, v in zip("HPKQ", [9., 16., 2., 5.], strict=True)}
        q = f(x, y, allowed, 2., b)
        self.assertEqual((q["n"], q["first"], q["last"], q["gap"]), (1, "b", "b", 9.))
        near(math.exp(q["common"]), 3.)
        near(math.exp(q["low"]), 9./4)
        near(math.exp(q["high"]), 16.**2/36)
        b["P"]["b"] = 11.
        with self.assertRaises(ValueError):
            f(x, y, allowed, 2., b)

    def test_clock(self):
        p = {("atk_BI", t): dict(last=t+"-19", n=5, common=i, spread=i**2, low=None, high=None)
             for i, t in enumerate(study.panel.DATES)}
        q = {t: dict(days=31, grade_n=30., battery=21., industry=9.) for t in study.panel.DATES}
        for lag in (0, 1, 2, -1):
            r = study.an.aligned(p, q, "grade", "atk_BI", "grade", lag)
            self.assertEqual(len(r["a"]), 65)
            self.assertEqual(r["a"][0, 1], 5-2*lag)
        p["atk_BI", "2020-01"]["n"] = 4
        with self.assertRaises(ValueError):
            study.an.aligned(p, q, "grade", "atk_BI", "grade", 2)
        p["atk_BI", "2020-03"]["last"] = "2020-04-01"
        with self.assertRaises(ValueError):
            study.an.aligned(p, q, "grade", "atk_BI", "grade", 1)

    def test_shared_levels(self):
        t = months("2023-11", "2024-02")
        a = {m: (k, k-.5, k+.75) for k, m in enumerate(t)}
        weights = np.array([3., 3., -2.])
        v = study.an.influence(t[1:], a, weights, 1.)
        options = [np.diff(z) @ weights for z in itertools.product(*(d[1:] for d in a.values()))]
        near(v, [sum(weights), min(options), max(options)])

    def test_identity(self):
        for box in [((4, 4.4), (3, 4), (-2, -.1)), ((1, 1.5), (1.8, 3), (-1., -.3)),
                    ((0., 1.), (0., 1.), (-2., 0.))]:
            r = study.load.identity(*box)
            for key, obj in zip(("q", "k", "u", "difference"), [*np.eye(3), np.array([0., -1., 1.])],
                                strict=True):
                lo, hi = lp(box, obj), lp(box, -obj)
                if lo is None:
                    self.assertFalse(r)
                else:
                    near(r[key], [lo, -hi])

    def test_cubic(self):
        rng = np.random.default_rng(216343)
        y = rng.normal(size=14)
        x, c = rng.normal(size=(2, 14, 6))
        tensor = study.switch.cubic(y, x, c)
        for w in [*np.eye(6), *rng.dirichlet(np.ones(6), size=32)]:
            a, b = x @ w, c @ w
            actual = (y @ a)*(b @ b) - (y @ b)*(b @ a)
            near(actual, np.einsum("ijk,i,j,k", tensor, w, w, w))
            self.assertTrue(tensor.min()-1.e-10 <= actual <= tensor.max()+1.e-10)


def daily_check(root, p, q):
    raw = rows(root / "216A/matrix.csv", read(study.panel.CERTS["emp216"])["local_sha256"]["matrix.csv"])
    bank = mapped(raw, "day")
    wind = {}
    for code, left, right in (("atk_BI", "E", "I"), ("wind_HB", "D", "B"), ("atk_HB", "R", "E")):
        by_month = {}
        for day in sorted(bank):
            if day[:7] in q and bank[day][left] and bank[day][right]:
                by_month.setdefault(day[:7], []).append(day)
        for t in q:
            r, days = p[code, t], by_month.get(t, [])
            require(len(days) == int(r["n"]), "Independent daily counts")
            if not days:
                require(not r["spread"], "Cannot impute")
                continue
            require(days[0] == r["first"] and days[-1] == r["last"], "Endpoints")
            a, b = [np.array([float(bank[d][k]) for d in days]) for k in (left, right)]
            s, c = np.log(a/b), np.log(np.sqrt(a*b)/float(q[t]["cpi"]))
            near([r["spread"], r["common"], r["gap"], r["ratio_of_means"], r["close_spread"]],
                 [s.mean(), c.mean(), np.mean(a-b), np.log(a.mean()/b.mean()), s[-1]])
            if code == "wind_HB":
                wind[t] = np.column_stack([s, c])
            elif code == "atk_BI":
                h, k, high, upper = [np.array([float(bank[d][x]) for d in days]) for x in "HKPQ"]
                # If arithmetic price product a*b is fixed, b=a*b/new_a.
                least, most = np.maximum(h, a*b/upper), np.minimum(high, a*b/k)
                near([r["low"], r["high"]], [np.mean(np.log(z*z/(a*b))) for z in (least, most)])
                if r["grade_axis"]:
                    third = np.array([float(bank[d]["R"]) for d in days])
                    near([r[x] for x in ("grade_axis", "hydroxide_axis", "axis_common")],
                         [s.mean(), np.log(third/np.sqrt(a*b)).mean(),
                          np.log(np.cbrt(a*b*third)/float(q[t]["cpi"])).mean()])
    return wind


def moments(p, q, rows0, deleted):
    dates = sorted(q)
    one = {}
    for r in deleted:
        one.setdefault(tuple(r[k] for k in ("period", "pair", "outcome", "lag")), []).append(r)
    for r in rows0:
        period, pair, key, lag = (r[k] for k in ("period", "pair", "outcome", "lag"))
        method = r["method"]
        start, end = study.panel.PLAN["windows"][period]
        ids = range(dates.index(start), dates.index(end)+1+int(method == "tail"))
        indices = np.array([j for j in ids if method != "mines" or dates[j] != "2023-10"])
        i = indices-int(lag)
        require(min(i) >= 1 and max(i) < len(dates), "Price calendar")
        def y(k):
            return np.array([float(q[t][k] or 1.) for t in dates])
        def change(k):
            z = y(k)
            return np.log(z[indices]/z[indices-1])
        def x(k, level=False):
            v = np.array([float(p[pair, t][k] or 0.) for t in dates])
            return v[i] if level else v[i]-v[i-1]
        dd = change("days")
        ratios = dict(grade=("battery", "industry", "industry"),
                      sc_contrast=("sc", "mica", "salt"), util_sc=("u_sc", "u_mica", "u_salt"),
                      mica_salt=("mica", "salt", "salt"), util_mica_salt=("u_mica", "u_salt", "u_salt"),
                      smelt_vs_sc=("smelt", "sc", "sc"))
        if key in ratios:
            a, b, c = ratios[key]
            target = change(a)-(change(b)+change(c))/2
        elif key.endswith("_share"):
            v = y("battery")/(y("battery")+y("industry")) if key[0] == "b" else y("sc")/y("primary")
            target = v[indices]-v[indices-1]
        else:
            target = change(key) - (0. if key.startswith("u_") else dd)
        z = [x("common"), dd]
        if method != "no_total" and (key in ratios or key.endswith("_share")):
            fields = ["battery", "industry"] if period == "grade" else ["sc", "mica", "salt"]
            if method != "geom":
                fields = ["grade_n" if period == "grade" else "primary"]
            z.append(np.mean([change(k) for k in fields], axis=0)-dd)
        if method == "count":
            now = x("n", True)
            z.append(np.log(now/(now-x("n"))))
        if method == "mines":
            z.append(change("mine")-change("mine_mica"))
        if method.endswith("_axis"):
            z[0] = x("axis_common")
            z.append(x("grade_axis" if method == "hydroxide_axis" else "hydroxide_axis"))
        use = method if method in ("close_spread", "ratio_of_means", "real_gap",
                                   "grade_axis", "hydroxide_axis") else "spread"
        exposure = x(use, method == "level")
        a = np.column_stack((target, exposure, *z))
        require(len(a) == int(r["n"]), "Sample size")
        near(r["partial"], independent(a))
        near(r["raw"], np.corrcoef(target, exposure)[0, 1])
        near(r["rank"], np.corrcoef(rankdata(target), rankdata(exposure))[0, 1])
        base, _ = shrink(a)
        full, _ = shrink(np.column_stack([a, exposure]))
        near(r["extra_r2"], (np.var(base[:, 0])-np.var(full[:, 0]))/np.var(target))
        if "drop1_lo" not in r:
            continue
        if r["before"]:
            split = "2022-10" if period == "grade" else "2024-04"
            mask = indices <= dates.index(split)
            near([r["before"], r["after"]], [independent(a[mask]), independent(a[~mask])])
        tests = one[period, pair, key, lag]
        first = np.array([dates.index(t["first"]) for t in tests])[:, None, None]
        width = np.array([int(t["width"]) for t in tests])[:, None, None]
        raw = np.array([i, i-1, indices, indices-1])
        keep = np.all((raw < first) | (raw >= first+width), axis=1)
        near(keep.sum(axis=1), [t["n"] for t in tests])
        mean = keep @ a / keep.sum(axis=1, keepdims=True)
        e = keep[:, :, None]*(a-mean[:, None, :])
        pc = np.linalg.inv(e.swapaxes(1, 2) @ e)
        near(-pc[:, 0, 1]/np.sqrt(pc[:, 0, 0]*pc[:, 1, 1]), [t["partial"] for t in tests])


def schedule(wind, sample):
    price_dates = [sample[0]["base"], *[r["prior"] for r in sample]]
    require(all(r["base"] < r["prior"] < r["month"] for r in sample), "Published calendar labels")
    sizes = set(len(wind[t]) for t in price_dates)
    grid = sorted({Fraction(i, n) for n in sizes for i in range(n+1)})
    mid = [(a+b)/2 for a, b in zip(grid, grid[1:])]
    dx = np.diff(np.array([[wind[t][int(len(wind[t])*u)] for t in price_dates] for u in mid]), axis=1)
    observed = np.array([[r[k] for k in ("target", "spread", "common", "days", "primary")]
                         for r in sample], float)
    near(observed[:, 1:3], np.average(dx, axis=0, weights=np.diff(np.array(grid, float))))
    return observed, dx


def polynomial(a, changes, q_level=None):
    """Compute coefficient extrema one slice at a time, using pairwise contractions."""
    z = np.column_stack((np.ones(len(a)), a[:, 3:]))
    m = np.eye(len(a))-z @ np.linalg.pinv(z)
    x, c = (m @ changes[:, :, j].T for j in range(2))
    y = m @ (a[:, 0] if q_level is None else np.diff(q_level.mean(axis=1)))
    s, t = y @ x, y @ c
    g, h = c.T @ c, (c.T @ x+x.T @ c)/2
    low, high = np.inf, -np.inf
    for i in range(len(s)):
        b = np.outer(s, g[i])-np.outer(t, h[i])
        score = (s[i]*g-t[i]*h+b+b.T)/3
        low, high = min(low, score.min()), max(high, score.max())
    _, base_norm = shrink(a)
    denom = base_norm*(a[:, 2] @ m @ a[:, 2])
    if q_level is None:
        return low/denom, high/denom
    level = np.where(np.arange(len(q_level)) % 2, -1., 1.)*(q_level[:, 1]-q_level[:, 0])/2
    error = np.linalg.norm(np.diff(level))*max(np.linalg.norm(v) for v in x.T)*max(np.diag(g))
    return (low-error)/denom


def vertices(box):
    """All feasible intersections in a two-dimensional strip, independent of closed forms."""
    q, k, u = box
    candidates = list(itertools.product(k, u))
    candidates += [(x, z-x) for x, z in itertools.product(k, q)]
    candidates += [(z-y, y) for y, z in itertools.product(u, q)]
    return np.array([(x+y, x, y) for x, y in candidates
                     if all(a-1.e-11 <= v <= b+1.e-11 for (a, b), v in zip(box, (x+y, x, y), strict=True))])


def input_boxes(root, q, answer):
    supply = root.parent / "供给扩张_20261225"
    base = mapped(rows(supply / "同源口径A/核验/monthly.csv"), "month")
    detail = rows(supply / "转产A/核验/checks.csv")
    books = mapped([r for r in rows(supply / "转产A/核验/bars.csv") if r["issue"] == "EA20261221"], "month")
    out = {}
    for width in ("0.12", "0.5"):
        count = {}
        def bounds(z, half=.5):
            return np.log([float(z)-half, float(z)+half])
        def rate(z):
            return bounds(z)-np.log(100.)
        for row in (r for r in detail if r["pt"] == width):
            t = row["month"]
            orig, bar = base[t], books[t]
            key = "2024" if t.startswith("2024") else "2025_on"
            rec = count.setdefault(key, dict(n=0, ea_smelt=0, th_smelt=0, ea_all=0, th_all=0, sc=0))
            rec["n"] += 1
            smelt, all_h = (bounds(bar[k], 2*float(width)*float(bar[k+"_scale"])) for k in ("smelt", "total"))
            if row["balance"]:
                bal = bounds(row["balance"])
                caustic = bounds(bar["caustic"], 2*float(width)*float(bar["caustic_scale"]))
                for val, other in [(all_h, bal), (smelt, np.log(np.exp(bal)-np.exp(caustic[::-1])))]:
                    val[0], val[1] = max(val[0], other[0]), min(val[1], other[1])
            ks, kh = (np.log([float(row[r+"0"]), float(row[r+"1"])]) for r in ("c", "h"))
            ea, th = (rate(orig[k]) for k in ("hydroxide_rate", "hydroxide_rate_th"))
            sc = [bounds(q[t]["sc"]), ks, rate(q[t]["u_sc"])]
            rec["sc"] += int(len(vertices(sc)) > 0)
            for k, u in (("ea", ea), ("th", th)):
                for label, amount in (("all", all_h), ("smelt", smelt)):
                    rec[k+"_"+label] += int(len(vertices((amount, kh, u))) > 0)
            out[width, t] = [smelt, kh, ea, *sc]
        require(count == answer["load_scopes"][width], "Scope test")
    return out


def load_replay(root, q, wind, trace, answer):
    boxes = input_boxes(root, q, answer)
    objectives = dict(joint_q=[1., 0., 0.], joint_k=[0., 1., 0.], joint_u=[0., 0., 1.],
                      joint_difference=[0., -1., 1.])
    for end, window in (("2026-05", "compatible"), ("2026-06", "compatible_june")):
        sample = [r for r in trace if "2025-02" <= r["month"] <= end]
        dates = months("2025-01", end)
        a, changes = schedule(wind, sample)
        if len(sample) != len(dates)-1:
            raise ValueError("Monthly continuity")
        for pt in ("0.12", "0.5"):
            bounds = [v for t in dates for v in boxes[pt, t]]
            check = answer["load_checks"][pt][window]
            if pt == "0.12":
                require(lp(bounds, np.zeros(len(bounds))) is None and check["missing_identity"] == 1,
                        "Keep the incompatibility in the narrower band")
                continue
            levels = {}
            for k, v in objectives.items():
                result = []
                for t in dates:
                    obs = boxes[pt, t]
                    h, s = vertices(obs[:3]) @ v, vertices(obs[3:]) @ v
                    result.append([h.min()-s.max(), h.max()-s.min()])
                levels[k] = np.array(result)
            for descriptor, width in (("primary", 5), ("no_total", 4)):
                z = check[descriptor]
                v = a[:, :width]
                e, d = shrink(v)
                w = np.diff(np.r_[0., -e[:, 1], 0.])/d
                for k, signs in objectives.items():
                    obj = np.kron(w, np.r_[signs, -np.asarray(signs)])
                    near(z[k], [lp(bounds, obj), -lp(bounds, -obj)])
                by_day = z["by_day"]
                near(polynomial(v, changes, levels["joint_q"]), by_day["quantity_all_weights"]["lower"])
                limits = []
                for dx in changes:
                    residual, denom = shrink(np.column_stack([v[:, 0], dx, v[:, 3:]]))
                    limits.append(np.diff(np.r_[0., -residual[:, 1], 0.])/denom)
                for k in ("joint_q", "joint_u", "joint_difference"):
                    option = np.asarray(limits)[:, :, None]*levels[k]
                    low = option.min(axis=2).sum(axis=1)
                    near([low.min(), option.max(axis=2).sum(axis=1).max(), np.sum(low > 0)],
                         [by_day[k][j] for j in ("min_low", "max_high", "low_positive")])


def local(root, out):
    answer = read(study.OUT)
    check_hashes(answer, study.FILES)
    require(answer == read(out / "audit.json"), "Certificate mismatch")
    data = {k: rows(out / k, h) for k, h in answer["local_sha256"].items()}
    p = {(r["pair"], r["month"]): r for r in data["prices.csv"]}
    q = mapped(data["production.csv"], "month")
    wind = daily_check(root, p, q)
    moments(p, q, data["main.csv"]+data["changes.csv"], data["delete_dates.csv"])
    trace = data["product_checks.csv"]
    for key, (first, last) in study.switch.WINDOWS.items():
        sample = [r for r in trace if first <= r["month"] <= last]
        a, dx = schedule(wind, sample)
        found = answer["post_hoc"][key]
        near(found["primary"]["partial"], independent(a))
        by_day = found["by_date"]
        near(polynomial(a, dx), [by_day["bound_lo"], by_day["bound_hi"]])
        rhos = [independent(np.column_stack((a[:, 0], b, a[:, 3:]))) for b in dx]
        near([min(rhos), max(rhos), len(rhos)], [by_day["min"], by_day["max"], by_day["n_percentiles"]])
    load_replay(root, q, wind, trace, answer)
    print("Local grade checks passed", answer["n"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, nargs=2)
    args, rest = parser.parse_known_args()
    if args.local:
        local(*args.local)
    else:
        unittest.main(argv=[__file__, *rest])
