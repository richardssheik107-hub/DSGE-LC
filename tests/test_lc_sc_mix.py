"""#309. Recreate relative route dispersion and the real spot covariance split.

--local BASE NIGHT FOLDER SUPPLY MARKET EXTENDED OUT uses only frozen
history blocks, no fitted policy arrays, training or distribution fitting.
"""
from calendar import monthrange
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_mix as mix
from scripts.lc_evidence.record import digest, mapped, read, require, rows
from tests import test_lc_sc_market as old, test_lc_sc_fresh_read as new

market = old.market
near = old.near
ROUTES = ["other", "mica", "salt"]
VIEWS = [k+"_"+u for u, k in product(("monthly", "daily"), ROUTES)]
CASES = old.CASES+[("fresh", l) for l in new.LABELS]
METRICS = "relative corr opposite ratio_sd total_sd spot_sc total_part share_part".split()
FIELDS = "group label index failed route".split()+METRICS
STARTS = sum(new.PARTS.values(), [])
KEYS = ["low", "med", "high"]


def independent(q, dp, dates, days=1.):
    """Use the joint covariance of growth in spot, SC, total, share and paired route."""
    def rate(x):
        return np.log(x[:, 1:]/x[:, :-1])[:, dates]
    sc, mica, salt = q.transpose(2, 0, 1)
    total = sc+mica+salt
    a, b = rate(sc/days), rate(total/days)
    inputs = [dp[:, dates], a, b, rate(sc/total)]
    result = {}
    for route, x in zip(ROUTES, (mica+salt, mica, salt), strict=True):
        u = rate(x/days)
        data = np.stack([*inputs, u, rate(sc/x)], axis=1)
        z = data-data.mean(2, keepdims=True)
        cov = z@z.swapaxes(1, 2)/(len(dates)-1)
        sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        norm = sd[:, 0]*sd[:, 1]
        parts = cov[:, 0, 1:4]/norm[:, None]
        near(parts[:, 0], parts[:, 1]+parts[:, 2], 1.e-12)
        result[route] = np.column_stack((sd[:, 5]/sd[:, 2], cov[:, 1, 4]/(sd[:, 1]*sd[:, 4]),
                                         np.mean(a*u < 0., axis=1), sd[:, 5], sd[:, 2], parts))
    return result


def crossing(x, size, upper):
    """First overlap of SD intervals allowed by a uniform monthly log-level error.

    The observed numerator can shrink by 4e and the denominator grow by 2e
    per change, with the n/(n-1) sample variance correction. Intersection is
    necessary, not evidence that any common sequence of errors works.
    """
    def possible(e):
        scale = e/np.sqrt(1.-1./size)
        return np.maximum(0., x[:, 3]-4*scale)/(x[:, 4]+2*scale) <= upper
    low, high = np.zeros(len(x)), 1.+x[:, 3]
    for _ in range(55):
        mid = (low+high)*.5
        ok = possible(mid)
        low, high = np.where(ok, low, mid), np.where(ok, mid, high)
    return np.where(possible(0.), 0., high)


def observed(base, night):
    dates = market.DATES
    levels, qty, _ = market.real_quantities(base, night)
    early = mapped(mix.t.rs.os.costs.panel(base), "month")
    late = mapped(market.load_table(night/"后期核验A", market.rm.ls.late.OUT, "levels.csv"), "month")
    raw = []
    for t in dates:
        parts = [[float(panel[t][k+end]) for k in ("sc", "mica", "salt")]
                 for panel, end in ((early, "_t"), (late, "")) if t in panel]
        require(parts and parts[0] == parts[-1] and sum(parts[0]) == qty[t], "Production overlap")
        raw.append(parts[0])
    days = np.array([monthrange(*map(int, d.split("-")))[1] for d in dates])
    cpi = np.array([float(levels[t]["cpi"]) for t in dates])
    links = market.load_table(night/"报价时点E", market.rm.qc.OUT, "links.csv")
    prices = []
    for rank, clock in product(range(1, 15), ("close", "settlement")):
        quotes = mapped([r for r in links if r["kind"] == "rank" and int(r["key"]) == rank
                         and r["quote"] == clock and r["month"] in dates[1:]], "month")
        prices.append([float(quotes[d]["spot"])-float(quotes[d]["old_spot"]) for d in dates[1:]])
    dp = np.asarray(prices)-np.log(cpi[1:]/cpi[:-1])
    near(dp[::2], dp[1::2])
    data = {k: [] for k in VIEWS}
    size = []
    for drop in [None, *dates]:
        keep = market.omit(drop)
        size.extend([len(keep)]*28)
        for unit, scale in (("monthly", 1.), ("daily", days)):
            tab = independent(np.broadcast_to(raw, (28, 22, 3)), dp, keep, scale)
            for k in ROUTES:
                data[k+"_"+unit].append(tab[k])
    require([size.count(n) for n in (19, 20, 21)] == [560, 56, 28], "No bridge across deletions")
    return {k: np.vstack(x) for k, x in data.items()}, np.array(size)


def extended_blocks(root, label, info):
    path = root/label/"extended"
    a = read(path/"audit.json")
    require(digest(path/"audit.json") == info["archive"] and a["meta"]["label"] == label
            and a["meta"]["design"] == "extended" and len(a["blocks"]) == 30, "Fresh identity")
    keys = "q q_sc q_mica q_salt spot sign passed".split()
    chunks = []
    for t, block in zip(range(0, 360, 12), a["blocks"], strict=True):
        f = path/f"t{t}.npz"
        require(digest(f) == block["sha"] and block["time"] == t, "Complete history")
        with np.load(f, allow_pickle=False) as z:
            ok = (abs(z["raw"]).max(-1) <= 1.e-8) & (z["floor"] > 0.) & (z["settlement"] <= 1.e-12)
            np.testing.assert_array_equal(z["passed"], ok)
            chunks.append({k: z[k] for k in keys})
    data = {k: np.concatenate([a[k] for a in chunks]).T for k in keys}
    np.testing.assert_array_equal(data["sign"], new.tape())
    return data


def model_case(day, market_root, extended, group, label, model, info=None):
    flags, tab = [], {k: [] for k in ROUTES}
    if group == "fresh":
        spans = {"extended": STARTS}
    else:
        spans = old.prior.STARTS
        folder = market_root/group/label
        meta = read(folder/"summary.json")
        require((meta["group"], meta["label"]) == (group, label) and meta["origin"] == 18
                and digest(folder/"windows.npz") == meta["sha"], "Input grid")
        if info is not None:
            require(info["source"] == meta["sha"], "Published window archive")
    for name, starts in spans.items():
        if name == "extended":
            z = extended_blocks(extended, label, info)
            volume = np.stack([z["q_"+k] for k in ("sc", "mica", "salt")], axis=2)
            near(volume.sum(2), z["q"], 1.e-12)
        else:
            z = old.archive(day, group, label, name, meta["inputs"][name])
            line, ore = 1+int(label in ("line", "both")), 1+int(label in ("ore", "both"))
            volume, _ = old.route(model, z["state"], z["q"], line, ore)
            if "q_sc" in z:
                near(volume, np.stack([z["q_"+k][:, :-1] for k in ("sc", "mica", "salt")], 2), 1.e-12)
        def collect(x):
            return np.concatenate([x[:, t:t+22] for t in starts])
        p = collect(z["spot"])
        flag = collect(~z["passed"]).any(1)
        flags.extend(flag)
        x = independent(collect(volume), np.log(p[:, 1:]/p[:, :-1]), list(range(21)))
        for k in ROUTES:
            tab[k].append(x[k])
    data = {k: np.vstack(t) for k, t in tab.items()}
    if group != "fresh":
        with np.load(folder/"windows.npz", allow_pickle=False) as grid:
            np.testing.assert_array_equal(grid["flags"], flags)
            near(grid["sc_monthly_0.5"][:, 0], data["other"][:, 5])
            near(grid["primary_monthly_0.5"][:, 8], data["other"][:, 4])
    return data, np.array(flags)


def check_ranges(d, x):
    for k, f in zip(KEYS, (np.min, np.median, np.max), strict=True):
        near(d[k], f(x, axis=0))


def public():
    for f in (mix.sm.OUT, mix.ext.OUT, mix.OUT):
        require(f.is_file(), "Required certificate missing: "+f.name)
    v = mix.validate(read(mix.OUT))
    require(mix.PLAN["dates"] == [market.DATES[0], market.DATES[-1]]
            and mix.PLAN["columns"] == METRICS and mix.PLAN["groups"] == ROUTES
            and list(v["observed"]) == VIEWS and list(v["local_sha256"]) == ["composition.csv"]
            and [(d["group"], d["label"]) for d in v["cases"]] == CASES, "Declared inputs")
    previous = read(mix.sm.OUT)
    fresh = read(mix.ext.OUT)["cases"]
    for c in v["cases"]:
        g, label = c["group"], c["label"]
        if g == "fresh":
            src, = [h for h in fresh if h["label"] == label]
            expected = sum(h["market"]["sc_monthly"]["bad"] for h in src["data"])
        else:
            hist, = [h for h in previous["results"] if (h["group"], h["label"], h["view"]) ==
                     (g, label, "sc_monthly")]
            expected = hist["bad"]
            near(c["distributions"]["other"]["med"][5], hist["med"][0])
        require(c["failed"] == expected, "Failure counts from original windows")
    for data in [v["observed"], *[c["distributions"] for c in v["cases"]]]:
        for k, d in data.items():
            lo, m, hi = [np.asarray(d[n]) for n in KEYS]
            require(lo.shape == (8,) and np.isfinite([lo, m, hi]).all()
                    and (lo <= m).all() and (m <= hi).all() and lo[[0, 3, 4]].min() > 0
                    and 0 <= lo[2] <= hi[2] <= 1 and np.abs([lo[[1, 5]], hi[[1, 5]]]).max() <= 1.+1.e-12,
                    "Range and support")
            anchor = data["other"+k[len(k.split("_")[0]):]]
            for col in d:
                near(d[col][4:], anchor[col][4:])
    for view, d in v["observed"].items():
        group, unit = view.split("_")
        for k in [*KEYS, "main"]:
            near(d[k][3], v["observed"][group+"_monthly"][k][3])
        t = previous["targets"]
        main = d["main"]
        near(main[5], t["sc_"+unit]["main"][0])
        near(main[4], t["primary_"+unit]["main"][8])
        near(main[6], t["primary_"+unit]["main"][0]*main[4]/t["sc_"+unit]["main"][8])
        for key, entries in (("old", v["cases"][:12]), ("extended", v["cases"][12:]),
                             ("combined", v["cases"])):
            p = v[key][view]
            near(p["opposite_low"], d["low"][2])
            near(p["opposite_high"], max(c["distributions"][group]["high"][2] for c in entries))
            ratio = max(c["distributions"][group]["high"][0] for c in entries)
            near(p["model_high"], ratio)
            # The numerator can be written as sd(total) * (observed_ratio - model_max).
            gap = max(0., d["low"][0]-ratio)/(4+2*ratio)
            require(d["low"][4]*gap*np.sqrt(18/19)-1.e-12 <= p["necessary_log_error"]
                    <= d["high"][4]*gap*np.sqrt(20/21)+1.e-12, "Bracketing bound")
        near(v["combined"][view]["necessary_log_error"],
             min(v[k][view]["necessary_log_error"] for k in ("old", "extended")))
    return v


def local(base, night, folder, supply, market_root, extended, out):
    v = public()
    require(v == read(out/"audit.json"), "Public and private records")
    # The #299 reader expects the same sibling layout as the archived runs.
    day = market_root.parent
    for path, expected in ((night, day.parent/"改期与市场_20261225"), (folder, day/"整程A"),
                           (supply, day/"重解A")):
        require(path.resolve() == expected.resolve(), "Original archive layout")
    ledger = rows(out/"composition.csv", v["local_sha256"]["composition.csv"])
    require(len(ledger) == 17280 and list(ledger[0]) == FIELDS, "All 5760 windows and 3 pairs")
    obs, counts = observed(base, night)
    for view, x in obs.items():
        check_ranges(v["observed"][view], x)
        near(v["observed"][view]["main"], x[18])
    older = read(mix.sm.OUT)["results"]
    later = read(mix.ext.OUT)["cases"]
    model = mix.t.rule.ss.ja.Joint(dict(s=4, label="separate"))
    pos, records = 0, []
    for c in v["cases"]:
        g, label = c["group"], c["label"]
        if g == "fresh":
            info, = [h for h in later if h["label"] == label]
        else:
            info, = [h for h in older if (h["group"], h["label"], h["view"]) == (g, label, "sc_monthly")]
        tab, flags = model_case(day, market_root, extended, g, label, model, info)
        records.append(tab)
        require(len(flags) == c["n"] and int(flags.sum()) == c["failed"], "Failure totals")
        for k in ROUTES:
            check_ranges(c["distributions"][k], tab[k])
            block = ledger[pos:pos+c["n"]]
            pos += c["n"]
            for i, row in enumerate(block):
                require([row[f] for f in FIELDS[:5]] == [g, label, str(i), str(flags[i]), k],
                        "Case, retained failure and window order")
            near([[float(row[col]) for col in METRICS] for row in block], tab[k])
    require(pos == len(ledger), "No remaining rows")
    for scope, subset in (("old", records[:12]), ("extended", records[12:]), ("combined", records)):
        for view, x in obs.items():
            grid = np.vstack([s[view.split("_")[0]] for s in subset])
            total = v[scope][view]
            upper = grid[:, 0].max()
            near([total[a] for a in ("model_high", "observed_low", "opposite_low", "opposite_high",
                                     "necessary_log_error")],
                 [upper, x[:, 0].min(), x[:, 2].min(), grid[:, 2].max(), crossing(x, counts, upper).min()])
    print("Verified 644 calendar/quote pairs, 5760 windows, 17280 route contrasts and 18 error bounds")


class Mix(unittest.TestCase):
    def test_covariance(self):
        rng = np.random.default_rng(309)
        q = np.exp(rng.normal(size=(7, 22, 3)))
        days = np.tile([30., 31.], 11)
        keep = market.omit("2025-09")
        dp = np.diff(np.log(q[:, :, 0]), axis=1)
        tables = [mix.measures(q, dp, d, np.array(keep)) for d in (1., days)]
        for d, data in zip((1., days), tables, strict=True):
            ref = independent(q, dp, keep, d)
            for k in ROUTES:
                near(data[k], ref[k])
                near(data[k][:, 3], tables[0][k][:, 3])
                near(data[k][:, 6:].sum(1), data[k][:, 5])
                if d is not days:
                    near(data[k][:, 5], 1.)
        q[0, 0, 1] = 0.
        self.assertRaises(ValueError, mix.groups, q)

    def test_minimum_error(self):
        size = np.array([19, 20, 21])
        x = np.zeros((3, 8))
        x[:, 3:5] = [[.01, .02], [.075, .10], [.18, .06]]
        for r in (.01, .5, .75, 1., 4.):
            near(mix.minimum_error(x, size, r), crossing(x, size, r), 1.e-14)

    def test_certificate(self):
        public()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
