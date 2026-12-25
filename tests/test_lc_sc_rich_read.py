"""#317. Disk-only checks of the new 646-column numerical projection.

--local RICH EXTENDED OUT uses the #285 training sources and the pinned
#299 market inputs in their original sibling directories. No refitting,
new equilibrium calls or high-order policy arrays are required here.
"""
from itertools import combinations_with_replacement
from math import comb
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import sc_rich_read as rep
from scripts.lc_evidence.record import check_hashes, digest, fingerprints, read, require, rows
from tests import test_lc_sc_solution as old, test_lc_sc_fresh_read as fresh, test_lc_sc_mix as mix
from tests import test_lc_sc_tail_read as tail, test_lc_wealth_stock as wealth


TAPES = {"replay": [32, 360, 202612250306], "holdout": [16, 360, 202612250317]}
LABEL = "separate"
LEDGER = ["design", "path", "start", "flagged", *mix.METRICS]
near = old.near


def features(z):
    # Explicit products, independent of the production index arrays.
    x = [old.aug.features(z)]
    for degree in (6, 7):
        columns = [np.prod(z[:, ids], axis=1) for ids in combinations_with_replacement(range(4), degree)]
        x.append(np.array(columns).T)
    return np.hstack(x)


def protocol():
    plan = read(rep.rich.DOC)
    require(plan == rep.PLAN and plan["label"] == LABEL and plan["s"] == 4 and plan["tapes"] == TAPES
            and plan["rows"] == [5632, 256, 256, 512] and plan["times"] == [59, 71, 83, 95]
            and plan["directions"] == [0, 1, 2, 3] and plan["powers"] == [6, 7]
            and plan["columns"] == [442, comb(9, 6), comb(10, 7)] and plan["raw"] == 1.e-8
            and plan["cash"] == 1.e-12 and rep.rich.rp.gp.PLAN["primary"] == [8, 9, 17, 4]
            and rep.ext.PLAN["starts"] == mix.STARTS and rep.mix.PLAN["columns"] == mix.METRICS,
            "Recorded basis, tapes, windows and thresholds")
    e = rep.rich.driver()
    require(e.PLAN["labels"] == [LABEL] and e.PLAN["alternatives"] == {LABEL: 0.}
            and e.PLAN["solver"] == e.PLAN["training"] == plan and e.PLAN["factors"] == [4]
            and e.PLAN["limit"] == 1.e-8 and e.PLAN["settlement"] == 1.e-12, "Same model")
    for key, (n, t, seed) in TAPES.items():
        require(seed not in (202612235171, 202612250310), "No training or earlier holdout seed")
        tape = np.column_stack((np.arange(n) % 16, np.random.default_rng(seed).integers(16, size=(n, t-1))))
        np.testing.assert_array_equal(e.tape(key), tape)
    np.testing.assert_array_equal(e.tape("replay"), fresh.tape())
    require(not np.array_equal(e.tape("replay")[:16], e.tape("holdout")), "New holdout")


def public():
    protocol()
    for f in (rep.sm.OUT, rep.ext.OUT, rep.mix.OUT, rep.OUT):
        require(f.is_file(), "Publication missing: "+f.name)
    v = rep.validate(read(rep.OUT))
    ref, = [h for h in read(rep.ext.OUT)["cases"] if h["label"] == LABEL]
    first, = [r for r in read(wealth.ws.aug.OUT)["cases"] if r["label"] == LABEL]
    rule = v["rule"]
    m = rule["metrics"]
    require(rule["prior"] == [first["sample"], first["candidate"], ref["correction"]]
            and ref["archive"] == v["reference"] and ref["policy"] == rule["policy"] == first["policy"]
            and rule["correction"] != ref["correction"] and rule["sample"] not in rule["prior"]
            and 0 < m["rank"] <= m["width"] == 646 and np.isfinite(list(m.values())).all()
            and m["largest"] >= m["smallest"] > 1.e-5*m["largest"], "Same series, fresh coefficients")
    files = {"dispersions.csv"}
    require(len({ref["archive"], *[h["archive"] for h in v["cases"]]}) == 3, "Distinct archives")
    for h in v["cases"]:
        n, T, _ = TAPES[h["design"]]
        failed = n-h["complete"]
        require(h["rule"] == "enriched" and h["s"] == 4 and h["label"] == LABEL and h["link"] == 0.
                and h["ratio"] is None and 0 <= h["balance"] < 1.e-12 and 0 <= h["parity"] < 1.e-12
                and h["k"] == ref["k"] and h["h"] == ref["h"] and 0 <= h["plan_check"] <= h["peak"]
                and 0 <= h["complete"] <= h["through60"] <= n and failed <= h["failures"] <= T*failed
                and (h["first"] is None) == (failed == 0)
                and (h["through60"] == n) == (h["first"] is None or h["first"] >= 60), "All paths")
        if h["failures"]:
            files.add("failures.csv")
        if h["design"] == "replay":
            if h["failures"] or ref["failures"]:
                files.add("contrast.csv")
            require(list(h["max_rel"]) == old.FIELDS and min(h["max_rel"].values()) >= 0
                    and h["lost"] <= n*T-ref["failures"], "Paired arrivals only")
        else:
            require(not set(h).intersection(("lost", "gained", "max_rel")), "No fictitious holdout pair")
        left = n
        for (a, b), segment in zip(fresh.PERIODS, h["blocks"], strict=True):
            require((segment["start"], segment["stop"]) == (a, b) and
                    max(0, left+segment["complete"]-n) <= segment["cumulative"] <= min(left, segment["complete"]),
                    "No restart")
            left = segment["cumulative"]
        market = h["market"]
        require(list(market) == fresh.market.VIEWS and len({z["bad"] for z in market.values()}) == 1
                and 0 <= market["sc_monthly"]["bad"] <= h["failures"], "Same flags across all views")
        lo, med, hi = [np.array(h["dispersion"][c]) for c in mix.KEYS]
        require(lo.shape == (8,) and (lo <= med).all() and (med <= hi).all()
                and lo[[0, 3, 4]].min() > 0 and 0 <= lo[2] <= hi[2] <= 1, "Route comparisons")
        near(med[4], market["primary_monthly"]["median"][8])
        near(med[5], market["sc_monthly"]["median"][0])
    require(set(v["local_sha256"]) == files, "Failure ledgers have separate roles")
    return v


def inputs(night, folder):
    a = night/"交互A"/"ratio"/"s4_separate"
    b = night/"扩区拟合A"/LABEL
    c = night/"资产存量A"/LABEL
    origin, first, last = read(a/"metadata.json"), read(b/"fit.json"), read(c/"fit.json")
    for meta, files in ((origin, rep.rich.rp.FILES), (first, wealth.ws.aug.FILES), (last, wealth.ws.FILES)):
        check_hashes(meta, files)
    p = read(folder/"metadata.json")
    check_hashes(p, rep.rich.FILES)
    require(p["plan"] == rep.PLAN and p["s"] == 4 and p["label"] == LABEL
            and p["ratio"] == origin["ratio"] == first["ratio"] == last["ratio"]
            and p["policy"] == origin["policy"] == first["policy"] == last["policy"]
            and p["prior"] == [origin["sample"], first["candidate"], last["file"]]
            and digest(folder/"rule.npz") == p["correction"] and digest(folder/"training.npz") == p["sample"],
            "Signed ancestry")
    wealth.design(night/"交互A", b, c, last, first)
    with np.load(folder/"training.npz", allow_pickle=False) as f, np.load(folder/"rule.npz", allow_pickle=False) as g:
        fit = dict(f)
        proj, beta = g["proj"], g["beta"]
    for key, shape in dict(added=(512, 27), now=(6656, 23), after=(6656, 8, 23), errors=(6656, 26)).items():
        require(fit[key].shape == shape and np.isfinite(fit[key]).all(), "All fit rows")
    require(beta.shape == (646, 24) and proj.shape == (23, 16) and np.isfinite(beta).all(), "Correction")
    originals, mark = [], 0
    for i, file in enumerate((a/"training.npz", b/"candidate.npz", c/"rule.npz")):
        with np.load(file, allow_pickle=False) as z:
            if i == 0:
                tape = np.random.default_rng(202612235171).integers(16, size=(32, 96))
                tape = np.vstack((tape, 15-tape))
                np.testing.assert_array_equal(tape, z["tape"])
                raw = z["states"]
                old.aug.trajectory(raw.reshape(96, 64, 27), tape.T)
                np.testing.assert_array_equal(fit["added"], tail.additions(raw, raw[0]))
                originals.append(raw[512:])
            else:
                np.testing.assert_array_equal(z["proj"], proj)
                originals.append(z["added"])
            n = len(originals[-1])
            for k in ("now", "after", "errors"):
                np.testing.assert_array_equal(fit[k][mark:mark+n], z[k][512 if i == 0 else 0:])
            mark += n
    states = np.vstack([*originals, fit["added"]])
    require(mark == 6144 and np.unique(states, axis=0).shape == (6656, 27), "No validation rows or duplicates")
    ids = np.concatenate([np.arange((t-8)*64, (t-7)*64) for t in rep.PLAN["times"] for _ in range(2)])
    keep = np.setdiff1d(np.arange(23), [10, 11, 12])
    u = fit["now"]
    near(u[mark:, keep], u[ids][:, keep], 1.e-12)
    near(u[mark:, 10], (states[mark:, 11]-raw[0, 11])/.02)
    np.testing.assert_array_equal(fit["after"][mark:, :, :3], fit["after"][ids, :, :3])
    # Settled wealth must imply one and the same spot price for both holders.
    value = u[mark:, 11:13]*.016-states[mark:, 12:14]+raw[0, 12:14]
    value += states[mark:, 14:16]*states[mark:, 16:17]-raw[0, 14:16]*raw[0, 16]
    hedge = states[mark:, 14:16]-raw[0, 14:16]
    near(value[:, 0]*hedge[:, 1], value[:, 1]*hedge[:, 0], 1.e-12)
    x = features(u@proj)
    err = fit["errors"][:, np.r_[0:11, 13:26]]
    stats = p["metrics"]
    near([stats[k] for k in ("before", "rms_in", "estimated_step")],
         [abs(err).max(), np.sqrt((err**2).mean()), abs(x@beta).max()], 1.e-14)
    x /= np.linalg.norm(x, axis=0)
    lam = np.linalg.eigvalsh(x.T@x)
    top = np.sqrt(lam[lam > 1.e-10*lam[-1]])
    near([len(top), top[0], top[-1]], [stats["rank"], stats["smallest"], stats["largest"]], 2.e-9)
    return p


def history(root, design, model, rule):
    tr = old.joint.transitions
    link = FunctionType(tr.__code__, dict(tr.__globals__, DRAWS=TAPES))
    checker = SimpleNamespace(DRAWS=TAPES, transitions=link, verify_raw=old.joint.verify_raw)
    read_path = FunctionType(old.history.__code__, dict(old.history.__globals__, joint=checker))
    fingerprint = tuple(rule[k] for k in ("policy", "correction", "sample"))
    h, data, bad = read_path(root/"runs"/design, LABEL, design, model, fingerprint, old.HEDGE,
                             rep.rich.driver().PLAN, fingerprints(rep.rich.FILES))
    for r in [h, *bad]:
        r["rule"] = "enriched"
    blocks = FunctionType(fresh.blocks.__code__, dict(fresh.blocks.__globals__, N=TAPES[design][0]))
    h["blocks"] = blocks(data)
    return h, data, bad


def matched(a, b):
    # Time-major stores, path-major contrast table. Preserve both persistent
    # failures and regressions. Nothing here pairs the holdout to the old tape.
    np.testing.assert_array_equal(a["sign"], b["sign"])
    np.testing.assert_array_equal(a["state"][0], b["state"][0])
    u, v = a["passed"], b["passed"]
    cells = np.bincount((2*u+v).ravel(), minlength=4)
    table = []
    for p, t in np.argwhere(~(u & v).T):
        table.append(dict(path=int(p), time=int(t), prior=a["peak"][t, p], after=b["peak"][t, p],
                          old_ok=u[t, p], new_ok=v[t, p]))
    return cells[1], cells[2], table


def quantities(data):
    def collect(name):
        return np.concatenate([data[name][j:j+22].T for j in mix.STARTS])
    q = np.stack([collect("q_"+k) for k in ("sc", "mica", "salt")], axis=2)
    p = collect("spot")
    result = mix.independent(q, np.log(p[:, 1:]/p[:, :-1]), list(range(21)))["other"]
    return result, ~collect("passed").all(1)


def local(root, extended, out):
    v = public()
    require(v == read(out/"audit.json"), "Same portable and private summaries")
    day = root.parent
    metadata = inputs(day.parent/"改期与市场_20261225", root)
    require(v["rule"] == {k: metadata[k] for k in v["rule"]}, "Frozen replacement")
    model = old.ss.ja.Joint(dict(s=4, label=LABEL))
    old.settings(model, 1, 1)
    ref, = [h for h in read(rep.ext.OUT)["cases"] if h["label"] == LABEL]
    rec, original, _ = fresh.archive(extended, LABEL, model, tuple(ref[k] for k in fresh.SOURCE),
                                     old.HEDGE, fingerprints(rep.ext.fresh.FILES))
    require(rec == {k: ref[k] for k in rec}, "Prior path flags and levels")
    prior, = [d for d in read(rep.mix.OUT)["cases"] if (d["group"], d["label"]) == ("fresh", LABEL)]
    q, flags = quantities(original)
    mix.check_ranges(prior["distributions"]["other"], q)
    require(prior["failed"] == flags.sum(), "Same old windows")
    target = day/"市场窗口A"/"expanded"/LABEL/"windows.npz"
    require([h["source"] for h in read(rep.sm.OUT)["results"]
             if (h["group"], h["label"]) == ("expanded", LABEL)] == [digest(target)]*6, "Unchanged targets")
    table = rows(out/"dispersions.csv", v["local_sha256"]["dispersions.csv"])
    require(len(table) == 576 and list(table[0]) == LEDGER, "Every declared comparison window")
    index, failures, contrast = 0, [], []
    for h in v["cases"]:
        d = h["design"]
        count = TAPES[d][0]
        rebuilt, z, errors = history(root, d, model, v["rule"])
        require(rebuilt == {k: h[k] for k in rebuilt}, "All residuals and recomputed balances")
        failures.extend(errors)
        if d == "replay":
            gained, lost, contrast = matched(original, z)
            require((h["gained"], h["lost"]) == (gained, lost), "All matched changes")
            for k in old.FIELDS:
                require(original[k].min() > 0., "Positive reference")
                near(h["max_rel"][k], (abs(z[k]-original[k])/original[k]).max())
        q, flags = quantities(z)
        mix.check_ranges(h["dispersion"], q)
        moments, bad, _, _ = fresh.packed(z, mix.STARTS)
        np.testing.assert_array_equal(flags, bad)
        with np.load(target, allow_pickle=False) as grid:
            for key in fresh.market.VIEWS:
                fresh.compare(fresh.comparison(grid[key], moments[key], flags), h["market"][key])
        segment = table[index:index+len(q)]
        index += len(q)
        for i, item in enumerate(segment):
            require([item[k] for k in LEDGER[:4]] ==
                    [d, str(i % count), str(mix.STARTS[i//count]), str(flags[i])], "Window and flag")
        mix.near([[float(item[k]) for k in mix.METRICS] for item in segment], q)
    require(index == len(table), "No omitted windows")
    for name, series in (("contrast.csv", contrast), ("failures.csv", failures)):
        if series:
            saved = rows(out/name, v["local_sha256"][name])
            require(saved == [{k: str(x) for k, x in r.items()} for r in series], "Every failure separately")
        else:
            require(not (out/name).exists(), "Undisclosed rows")
    print("Verified 6656 training rows, 11520 original nodes, 17280 challenger nodes and 576 windows")


class Rich(unittest.TestCase):
    def test_basis(self):
        protocol()
        rng = np.random.default_rng(317)
        x = rng.uniform(-1., 1., size=(12, 16))
        y = rep.rich.basis(x)
        self.assertEqual(y.shape, (12, 646))
        near(y, features(x))
        x[:, 4:] += 1.
        np.testing.assert_array_equal(y[:, 442:], rep.rich.basis(x)[:, 442:])
        x[:, :4] *= -1.
        z = rep.rich.basis(x)
        np.testing.assert_array_equal(y[:, 442:526], z[:, 442:526])
        np.testing.assert_array_equal(y[:, 526:], -z[:, 526:])

    def test_matched_flags(self):
        def make(ok):
            x = np.array(ok, dtype=bool)
            return dict(peak=np.where(x, 1.e-8, 2.e-8), passed=x, state=np.ones((2, 2, 27)), sign=x*0)
        a, b = make([[1, 0], [0, 1]]), make([[0, 0], [1, 1]])
        b["state"][1] += .1
        saved, lost, rows_ = matched(a, b)
        self.assertEqual((saved, lost), (1, 1))
        self.assertEqual([(r["path"], r["time"]) for r in rows_], [(0, 0), (0, 1), (1, 0)])
        b["state"][0] += .1
        self.assertRaises(AssertionError, matched, a, b)

    def test_publication(self):
        public()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
