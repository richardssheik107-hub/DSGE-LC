"""#299. Independent clocks, route reconstruction, model windows and support certificates.

--local WINDOWS AUDIT expects the full local study tree next to WINDOWS.
No policy files, training, optimization or LP replay. The archived primal
weights and dual contrasts prove distances for every four-coordinate hit.
"""
from calendar import monthrange
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import sc_market as sm
from scripts.lc_evidence.record import digest, fingerprints, mapped, read, require, rows
from tests import test_lc_market_candidates as prior, test_lc_reported_market as market


CASES = list(product(("reference1", "reference4", "expanded"), ("separate", "plus", "minus")))
CASES += [("supply", k) for k in ("line", "ore", "both")]
VIEWS = [a+"_"+b for a, b in product(("primary", "sc"), ("monthly", "daily", "load"))]
WEIGHTS = [.5, 0, 1]
COUNTS = "n bad joint joint_bad volume eight hull hull_bad clock common".split()
EPS = 1.e-8


def near(a, b, tol=2.e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0., equal_nan=False)


def totals(tab):
    return {col: sum(s[col] for s in tab) for col in COUNTS}


def nested(s, count):
    require(all(type(s[k]) is int and 0 <= s[k] <= count for k in COUNTS)
            and s["n"] == count and s["hull_bad"] <= min(s["hull"], s["joint_bad"])
            and s["hull"]-s["hull_bad"] <= s["joint"]-s["joint_bad"] <= count-s["bad"]
            and max(s["clock"], s["joint_bad"]) <= s["joint"] and s["joint_bad"] <= s["bad"]
            and max(0, s["volume"]+s["joint"]-count) <= s["eight"] <= min(s["joint"], s["volume"])
            and s["volume"] <= s["common"], "Distinct joint, dispersion and scale counts")


def public():
    require(sm.OUT.is_file(), "Published #299 certificate required")
    v = sm.validate(read(sm.OUT))
    require(sm.CONFIG == CASES and sm.COLS == market.LABELS and v["plan"]["stock"] == WEIGHTS
            and v["plan"]["designs"] == list(prior.SPEC) and list(v["targets"]) == VIEWS
            and sm.t.mo.EPS == EPS and sm.t.mc.PLAN["starts"] == prior.STARTS
            and list(v["counts"]) == VIEWS, "Registered windows and labels")
    require(set(v["local_sha256"]) == {"comparisons.csv", "support.csv"}, "Complete private tables")
    real = read(sm.t.rm.OUT)["market"]
    origin = v["targets"]["primary_monthly"]
    near(origin["main"], real["full"]["primary"])
    old = read(sm.t.mc.OUT)["reports"]
    for side in ("low", "high"):
        near(origin[side], real["relaxed"][side])
    for view, d in v["targets"].items():
        lo, x, hi = (np.asarray(d[k]) for k in ("low", "main", "high"))
        require(x.shape == lo.shape == hi.shape == (11,) and (lo <= x).all() and (x <= hi).all()
                and lo[7:].min() > 0 and max(abs(lo[:7]).max(), abs(hi[:7]).max()) <= 1.+1.e-12,
                "Historical moments")
        for k in ("low", "main", "high"):
            take = [1, 5, 6, 7, 9, 10]
            near(np.asarray(d[k])[take], np.asarray(origin[k])[take])
        require(set(v["counts"][view]) == set(map(str, WEIGHTS)), "All inventory definitions")
        for r in v["counts"][view].values():
            nested(r, 12*352)
        require(v["counts"][view]["0.5"] == totals([x for x in v["results"] if x["view"] == view]),
                "Totals at the common reading")
    require([(r["group"], r["label"], r["view"]) for r in v["results"]] ==
            [(g, l, k) for g, l in CASES for k in VIEWS], "Order")
    for g, l in CASES:
        data = [r for r in v["results"] if (r["group"], r["label"]) == (g, l)]
        require(len({r["source"] for r in data}) == len({r["bad"] for r in data}) == 1
                and len(bytes.fromhex(data[0]["source"])) == 32, "Pinned history and retained flags")
        for s in data:
            nested(s, 352)
            require(len(s["single"]) == len(s["med"]) == 11 and len(s["min_multiplier"]) == 4
                    and 0 <= min(s["single"]) <= max(s["single"]) <= 352 and min(s["min_multiplier"]) > 0.
                    and np.isfinite(s["med"]).all() and min(s["med"][7:]) > 0., "Marginals")
        for a, b in ((0, 1), (3, 4)):
            require(data[a]["med"] == data[b]["med"], "Constant model calendar")
        if g.startswith("reference"):
            base = [r["stats"] for r in old if r["weight"] == .5 and r["s"] == int(g[-1]) and r["label"] == l]
            require(len(base) == 2 and sum(r["joint"] for r in base) == data[0]["joint"]
                    and np.sum([r["inside"] for r in base], axis=0).tolist() == data[0]["single"], "#265")
    return v


def observed(day):
    """Join the #248 verified stock levels to each contract and #292 survey denominator."""
    base = day.parent
    night = base/"改期与市场_20261225"
    dates = market.DATES
    levels, q, inv = market.real_quantities(base, night)
    links = market.load_table(night/"报价时点E", sm.t.rm.qc.OUT, "links.csv")
    cap = mapped(market.load_table(day/"同源口径A/核验", sm.t.growth.CAP, "monthly.csv"), "month")
    early = mapped(sm.t.rs.os.costs.panel(base), "month")
    late = mapped(market.load_table(night/"后期核验A", sm.t.rm.ls.late.OUT, "levels.csv"), "month")
    routes = {}
    for t in dates:
        cells = [[float(data[t][k+suffix]) for k in ("sc", "mica", "salt")]
                 for data, suffix in ((early, "_t"), (late, "")) if t in data]
        require(cells and cells[0] == cells[-1] and sum(cells[0]) == q[t], "Route input overlap")
        routes[t] = cells[0][0]
    days = np.array([monthrange(*map(int, t.split("-")))[1] for t in dates])
    order = []
    for rank, quote in product(range(1, 15), ("close", "settlement")):
        hits = mapped([r for r in links if r["kind"] == "rank" and int(r["key"]) == rank
                       and r["quote"] == quote and r["month"] in dates[1:]], "month")
        panel = []
        for a, b in zip(dates, dates[1:]):
            t = hits[b]
            require(t["current"][:7] == b and t["previous"][:7] == a and
                    t["contract"] == "LC"+str(np.datetime64(b)+1)[2:].replace("-", ""), "Contract month")
            price = float(t["spot"])-float(t["old_spot"])-np.log(float(levels[b]["cpi"])/float(levels[a]["cpi"]))
            panel.append([price, 0., np.log(inv[b]/inv[a]), float(t["future"])-float(t["spot"])])
        order.append(panel)
    series = np.asarray(order)
    result = {}
    for name, output in (("primary", q), ("sc", routes)):
        size = np.array([float(cap[t]["primary"]) if name == "primary" else
                         (float(cap[t]["sc_low"])+float(cap[t]["sc_high"]))/2 for t in dates])
        for view, divisor in (("monthly", 1.), ("daily", days), ("load", size)):
            level = np.array([output[t] for t in dates])/divisor
            series[:, :, 1] = np.log(level[1:]/level[:-1])
            # Omitting one level removes both adjacent differences. No synthetic lag links.
            result[name+"_"+view] = np.asarray([[market.moments(panel, market.omit(t))
                                                 for t in [None, *dates]] for panel in series])
    return result


def route(model, states, volume, line, ore):
    """Solve for the three own quantities and the common MC in a four-row linear system."""
    prev, next_ = states[:, :-1], states[:, 1:]
    shared = .5*(.75*prev[..., 19]+.25*next_[..., 19]/.99)
    slots = next_[..., 20:23]*model.other
    extra = next_[..., 25:27]-prev[..., 25:27]
    slope = model.slopes*np.array([line, 1., 1.])
    unit = model.other*model.c0.q
    n = shared.shape
    A, b = np.zeros((*n, 4, 4)), np.zeros((*n, 4))
    A[..., :3, 3] = -1
    A[..., 3, :3] = 1
    b[..., 3] = volume[:, :-1]-shared
    require(np.all(model.expo == 1.), "Common cost innovation drops out")
    for i, k in enumerate((ore*model.c0.spot, model.c0.spot, 0.)):
        A[..., i, i] = slope[i]/slots[..., i]+k/unit[i]
        b[..., i] = slope[i]*model.c0.q/model.A
        if i < 2:
            b[..., i] += k*(1.-extra[..., i])
    own = np.linalg.solve(A, b[..., None])[..., :3, 0]
    level = own+shared[..., None]*[.6, .2, .2]
    available = prev[..., 6]+.45*prev[..., 9]+.80*prev[..., 10]
    require(min(own.min(), slots.min(), available.min()) > 0., "Interior dispatch")
    near(level.sum(-1), volume[:, :-1], 1.e-12)
    return level, available


def archive(day, group, label, design, info):
    n, T, seed = prior.SPEC[design]
    if group == "supply":
        root = day/"重解A"/"histories"/label/design
        rule = read(day/"重解A"/"rules"/label/"metadata.json")
        identity = rule["policy"], rule["correction"]
    elif group == "expanded":
        root = day/"整程A"/label/design
        rule, = [r for r in read(sm.t.sr.sp.ws.OUT)["cases"] if r["label"] == label]
        identity = rule["policy"], rule["file"]
    else:
        root = day.parent/"改期与市场_20261225/交互A/ratio_paths"/f"s{group[-1]}_{label}"/design
        rule, = [r for r in read(sm.t.mc.rj.OUT)["cases"]
                 if (r["s"], r["label"], r["design"]) == (int(group[-1]), label, design)]
        identity = rule["policy"], rule["correction"]
        require(rule["archive"] == info["archive"], "#256 source")
    a = read(root/"audit.json")
    meta = a["meta"]
    require(digest(root/"audit.json") == info["archive"] and len(a["blocks"]) == T//12
            and meta["design"] == design and meta["label"] == label
            and identity == (info["policy"], info["correction"]) == (meta["policy"], meta["correction"]),
            "Paired history inputs")
    cols = "q spot forward inv physical state sign passed".split()
    if not group.startswith("reference"):
        cols += ["q_sc", "q_mica", "q_salt"]
    chunks = []
    for t, block in zip(range(0, T, 12), a["blocks"], strict=True):
        file = root/f"t{t}.npz"
        require(block["time"] == t and digest(file) == block["sha"], "Monthly archive")
        with np.load(file, allow_pickle=False) as z:
            peak = abs(z["raw"]).max(-1)
            ok = (peak <= 1.e-8) & (z["floor"] > 0.) & (z["settlement"] <= 1.e-12)
            require(ok.shape == (12, n) and np.array_equal(ok, z["passed"])
                    and (~ok).sum() == block["failures"], "All states included")
            chunks.append({k: z[k] for k in cols})
    z = {k: np.concatenate([d[k] for d in chunks]).swapaxes(0, 1) for k in cols}
    require(info["points"] == n*T and info["failures"] == (~z["passed"]).sum(), "All dates")
    draw = np.random.default_rng(seed).integers(16, size=(n, T-1))
    np.testing.assert_array_equal(z["sign"], np.column_stack([np.arange(n) % 16, draw]))
    return z


def model_moments(levels):
    require(levels.shape[1:] == (22, 4), "No follow-up observations")
    diff = np.log(levels[:, 1:, :3]/levels[:, :-1, :3])
    basis = np.log(levels[:, 1:, 3]/levels[:, 1:, 0])
    cov = prior.covariance(np.concatenate([diff, basis[..., None]], axis=2))
    lag = prior.correlation(prior.covariance(np.stack([diff[:, :-1, 2], diff[:, 1:, 1]], axis=2)))
    residual = cov[:, 2:, 2:]-cov[:, 2:, :2]@np.linalg.solve(cov[:, :2, :2], cov[:, :2, 2:])
    corr = prior.correlation(cov)
    return np.column_stack([corr[:, 0, 1], corr[:, 0, 2], prior.correlation(residual)[:, 0, 1],
                            lag[:, 0, 1], corr[:, 1, 2], corr[:, 2, 3], corr[:, 0, 3],
                            np.sqrt(np.diagonal(cov, axis1=1, axis2=2))])


def model_windows(day, group, label, meta, model):
    a, b = int(label in ("line", "both"))+1, int(label in ("ore", "both"))+1
    parts, failed = {}, []
    for design, starts in prior.STARTS.items():
        z = archive(day, group, label, design, meta["inputs"][design])
        units, k = route(model, z["state"], z["q"], a, b)
        if "q_sc" in z:
            near(units, np.stack([z["q_"+r][:, :-1] for r in ("sc", "mica", "salt")], -1), 1.e-12)
        def collect(x):
            return np.concatenate([x[:, j:j+22] for j in starts])
        p, f, q, i, h = (collect(z[k]) for k in ("spot", "forward", "q", "inv", "physical"))
        cap = collect(k)
        failed.extend(collect(~z["passed"]).any(1))
        for w in WEIGHTS:
            inv = i*(1-w)+h*w
            for key, volume in (("primary", q), ("sc", collect(units[..., 0]))):
                for view, y in (("monthly", volume), ("load", volume/cap)):
                    levels = np.stack([p, y, inv, f], axis=2)
                    early = model_moments(levels)
                    parts.setdefault(f"{key}_{view}_{w}", []).append(early)
    return {k: np.vstack(v) for k, v in parts.items()}, np.asarray(failed)


def proofs(targets, x, row):
    """Verify both directions of the max-norm distance bound, without a new LP."""
    g = targets[..., :4]
    points = g.reshape(-1, 4)
    weights = np.zeros(len(points))
    for i, value in row["weights"]:
        require(type(i) is int and 0 <= i < len(points) and value > 0 and weights[i] == 0,
                "Unique nonnegative support")
        weights[i] = value
    contrast = np.array(row["contrast"])
    require(contrast.shape == (4,) and abs(contrast).sum() <= 1.+EPS, "Dual norm")
    near(weights.sum(), 1., EPS)
    primal = np.linalg.norm(x-weights@points, ord=np.inf)
    dual = x@contrast-max(points@contrast)
    nearest = np.linalg.norm(x-points, axis=1, ord=np.inf).min()
    near([primal, dual, nearest], [row["distance"], row["gap"], row["nearest"]], 1.e-10)
    require(abs(primal-dual) <= EPS and 0 <= primal <= nearest+EPS,
            "Global supporting contrast and convex combination")
    return primal


def identify(g, values, flags, facets, get=None):
    """One set of 352 windows. A common scale factor is not a correlation test."""
    require(g.shape == (28, 23, 11) and values.shape == (352, 11) and flags.shape == (352,)
            and flags.dtype == bool and np.isfinite(values).all() and np.isfinite(g).all()
            and min(g[..., 7:].min(), values[:, 7:].min()) > 0., "All market and model rows")
    a = g.reshape(-1, 11)
    passed = (a.min(0) <= values) & (a.max(0) >= values)
    joint = passed[:, :4].sum(1) == 4
    vol = passed[:, 7:].sum(1) == 4
    intervals = np.stack((a[:, 7:].min(0), a[:, 7:].max(0)))/values[:, None, 7:]
    lower, upper = intervals[:, 0].max(1), intervals[:, 1].min(1)
    hit = np.zeros(len(values), dtype=bool)
    clocks = 0
    for i in np.flatnonzero(joint):
        x = values[i, :4]
        one = sum(bool(((panel[:, :4].min(0) <= x) & (x <= panel[:, :4].max(0))).all()) for panel in g)
        clocks += int(one > 0)
        violations = (facets[:, :4]@x+facets[:, 4])/np.abs(facets[:, :4]).sum(1)
        if get is not None:
            r = get(int(i))
            require(r["row"] == i and r["failed"] == flags[i] and r["clocks"] == one,
                    "One LP row for each in-box point")
            dist = proofs(g, x, r)
            require(violations.max() <= dist+EPS and (violations.max() >= -EPS or dist <= EPS),
                    "Independent facet test")
            hit[i] = dist <= EPS
        else:
            # Pre-publication arithmetic only. Never classify a near-boundary
            # exterior point by a loose facet bound.
            require(violations.max() <= 0. or violations.max() > EPS, "Need LP certificate")
            hit[i] = violations.max() <= 0.
    s = dict(n=len(flags), bad=int(flags.sum()), single=passed.sum(0).tolist(), joint=int(joint.sum()),
             joint_bad=int(flags[joint].sum()), volume=int(vol.sum()), eight=int(vol[joint].sum()),
             hull=int(hit.sum()), hull_bad=int(flags[hit].sum()), clock=clocks,
             common=int((lower <= upper).sum()), best_ratio=float(min(lower/upper)),
             min_multiplier=intervals[:, 0].min(0).tolist(), med=np.median(values, axis=0).tolist())
    nested(s, 352)
    return s


def case(folder, group, label, signature, obs, model, facets, support=None):
    path = folder/group/label
    meta = read(path/"summary.json")
    file = path/"windows.npz"
    require(meta["sha256_lf"] == signature and meta["plan"] == sm.PLAN
            and (meta["group"], meta["label"]) == (group, label) and meta["columns"] == market.LABELS
            and meta["origin"] == 18 and meta["sha"] == digest(file) and list(meta["targets"]) == VIEWS
            and list(meta["inputs"]) == list(meta["error"]) == list(prior.SPEC)
            and all(0 <= x < 1.e-12 for x in meta["error"].values()), "Window identity")
    simulated, flags = model_windows(folder.parent, group, label, meta, model)
    results = {}
    with np.load(file, allow_pickle=False) as z:
        expected = {"flags", *VIEWS, *(k+"_"+str(w) for k, w in product(VIEWS, WEIGHTS))}
        require(set(z.files) == expected, "Full model panel")
        np.testing.assert_array_equal(z["flags"], flags)
        for key in VIEWS:
            g = z[key]
            near(g, obs[key])
            np.testing.assert_array_equal(g[18, 0], meta["targets"][key])
            for w in WEIGHTS:
                tag = (group, label, key, w)
                col = key+"_"+str(w)
                data = z[col]
                ref = col.replace("_daily_", "_monthly_")
                if col != ref:
                    np.testing.assert_array_equal(data, z[ref])
                near(data, simulated[ref])
                get = None if support is None else lambda i: support.pop((*tag, i))
                result = identify(g, data, flags, facets[key], get)
                results[tag] = result
    return meta["sha"], results


def compare(rec, stats):
    require(set(stats) == set(rec)-{"group", "label", "view", "weight", "source"}, "Fields")
    for k, v in stats.items():
        if k in ("best_ratio", "med", "min_multiplier"):
            near(v, rec[k], 1.e-12)
        else:
            require(v == rec[k], k)


def tag(row):
    return row["group"], row["label"], row["view"], float(row["weight"])


def local(folder, out):
    v = public()
    require(v == read(out/"audit.json"), "Private and public records")
    summary = rows(out/"comparisons.csv", v["local_sha256"]["comparisons.csv"])
    proof = rows(out/"support.csv", v["local_sha256"]["support.csv"])
    require([tag(t) for t in summary] == [(g, l, k, w) for g, l in CASES for k, w in product(VIEWS, WEIGHTS)],
            "All 216 comparisons, no omission or duplication")
    details = {}
    for r in summary:
        details[tag(r)] = {k: json.loads(t) for k, t in r.items() if k not in ("group", "label", "view", "weight")}
    support = {}
    for r in proof:
        require(r["failed"] in ("True", "False"), "Window flag")
        entry = {k: json.loads(t) for k, t in r.items() if k not in ("group", "label", "view", "weight", "failed")}
        support[(*tag(r), entry["row"])] = dict(entry, failed=r["failed"] == "True")
    require(len(support) == len(proof), "Distinct supporting rows")
    main = {tag(r): r for r in v["results"]}
    obs = observed(folder.parent)
    facets = {}
    for key, g in obs.items():
        near(v["targets"][key]["main"], g[18, 0])
        near(v["targets"][key]["low"], g.min((0, 1)))
        near(v["targets"][key]["high"], g.max((0, 1)))
        facets[key] = ConvexHull(g[..., :4].reshape(-1, 4)).equations
    model = sm.t.rule.ss.ja.Joint(dict(s=4, label="separate"))
    signature = fingerprints(sm.FILES)
    pieces = {}
    for group, label in CASES:
        sha, d = case(folder, group, label, signature, obs, model, facets, support)
        for key, stats in d.items():
            compare(details.pop(key), stats)
            if key[-1] == .5:
                r = main.pop(key)
                require(r["source"] == sha, "One archive per model")
                compare(r, stats)
            pieces[key] = stats
    require(not (support or details or main), "No unused rows")
    for view, w in product(VIEWS, WEIGHTS):
        val = totals([pieces[g, l, view, w] for g, l in CASES])
        require(v["counts"][view][str(w)] == val, "All 4224 windows per output and weight")
    for old in read(sm.t.mo.OUT)["summary"]:
        val = totals([pieces[g, l, "primary_monthly", old["weight"]] for g, l in CASES if g.startswith("reference")])
        for field, oldfield in (("hull", "hull"), ("joint", "rect"), ("clock", "one_clock"), ("common", "scale")):
            require(val[field] == old[oldfield], "#271 reconciliation")
    print("Verified 6 x 644 historical vectors, 12 x 352 windows, 216 comparisons and", len(proof), "LP pairs")


class Market(unittest.TestCase):
    def test_public(self):
        public()

    def test_route_equations(self):
        # Synthetic unit test of both cost modifiers, independent of any
        # completed policy. Change the raw buffer separately from utilization.
        from types import SimpleNamespace
        m = SimpleNamespace(other=np.array([.31, .28, .21]), mix=np.array([.6, .2, .2]),
                            slopes=np.full(3, .85), expo=np.ones(3), A=.3, loss=.99, kR=.55,
                            c0=SimpleNamespace(q=.22, spot=.55), e=.25, tau=.5,
                            p=SimpleNamespace(ramp_weights=(.45, .8), m_bar=.2))
        m.r0 = m.c0.q/m.A
        m.feed0 = m.other[:2]*m.c0.q
        states = np.zeros((2, 4, 27))
        states[..., [1, 6, 9, 10, 19]] = [.01, .61, .01, .02, .085]
        states[..., 20:23] = [.31, .28, .30]
        states[1, 2, 25:27] = [.02, -.01]
        volume = np.array([[.20, .23, .22, .21], [.21, .2, .22, .20]])
        for line, ore in product((1, 2), repeat=2):
            tested = SimpleNamespace(**vars(m))
            tested.slopes = m.slopes*[line, 1., 1.]
            tested.ore = ore
            expected, k = route(m, states, volume, line, ore)
            actual, size, err = sm.t.recover(tested, dict(state=states, q=volume))
            near(actual, expected, 1.e-13)
            near(size, k, 1.e-13)
            self.assertLess(err, 1.e-12)

    def test_hull_distinct_from_box_and_scale(self):
        # Four-dimensional simplex. The first four coordinates alone define
        # convex support. Coordinates 4:7 are diagnostics and 7:11 are SDs.
        g = np.zeros((28, 23, 11))
        g.reshape(-1, 11)[:4, :4] = np.eye(4)
        g[..., 7:] = 1.
        x = np.ones((352, 11))
        x[0, :4] = .25
        x[0, 7:] = .5
        x[1, 7] = 2.
        flags = np.zeros(352, dtype=bool)
        flags[0] = True
        facets = ConvexHull(g[..., :4].reshape(-1, 4)).equations
        stats = identify(g, x, flags, facets)
        self.assertEqual([stats[k] for k in ("joint", "hull", "hull_bad", "volume", "eight", "common")],
                         [352, 1, 1, 350, 350, 351])
        row = dict(distance=.75, gap=.75, nearest=1., contrast=[.25]*4,
                   weights=[[k, .25] for k in range(4)])
        self.assertEqual(proofs(g, x[1, :4], row), .75)
        with self.assertRaises((AssertionError, ValueError)):
            proofs(g, x[1, :4], dict(row, contrast=[0.]*4))

    def test_calendar_and_partial(self):
        x = np.exp(np.random.default_rng(299).normal(size=(5, 22, 4)))
        for row, actual in zip(x, model_moments(x), strict=True):
            panel = np.column_stack((np.diff(np.log(row[:, :3]), axis=0), np.log(row[1:, 3]/row[1:, 0])))
            near(market.moments(panel, list(range(21))), actual)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
