"""#293. Check the complete archived paths and both sides of the old pressure grid.

--local PATHS ORIGINAL REPEAT requires a published certificate and every block.
No policy evaluation or reconstruction of unarchived future controls.
"""
import csv
import io
import sys
import unittest
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from scripts.lc_evidence import sc_repeat as rep
from scripts.lc_evidence.record import check_hashes, digest, fingerprints, read, require
from tests import test_lc_joint_comparison as jc, test_lc_inherited_inventory_read as ii
from tests.test_lc_candidate_paths import POSITIONS

LABELS = ("separate", "plus", "minus")
DESIGNS = ("first", "long")
DATES = ii.DATES
ROUTES = ("sc", "mica", "salt")
Q, P = ii.Q, ii.P
close = ii.close


def references():
    policy = read(rep.sp.ws.OUT)
    old = read(rep.end.ir.OUT)
    check_hashes(policy, rep.sp.ws.FILES)
    check_hashes(old, rep.end.ir.FILES)
    bank = {r["label"]: r for r in policy["cases"]}
    grid = {r["label"]: r for r in old["cases"] if r["s"] == 4}
    require(list(bank) == list(grid) == list(LABELS), "Three s=4 policies")
    for k in LABELS:
        rec = grid[k]["audit"]
        require(rec["arms"] == list(map(list, ii.ARMS)) and list(rec["dates"]) == list(map(str, DATES))
                and rec["label"] == k and rec["s"] == 4 and rec["fields"] == ii.FIELDS, "Pressure design")
        close([rec["q"], rec["p"]], [Q, P], 1.e-14)
    return bank, grid


def public():
    require(rep.OUT.is_file(), "Missing #293 certificate: full validation is pending")
    v = rep.validate(read(rep.OUT))
    bank, grid = references()
    require(v["plan"]["history"] == {k: list(jc.DRAWS[k]) for k in DESIGNS}
            and v["plan"]["thresholds"] == [1.e-8, 1.e-12, 0.] and rep.sp.PLAN["chunk"] == 12,
            "Frozen tapes, block and thresholds")
    require([(s["label"], s["design"]) for s in v["paths"]] == list(product(LABELS, DESIGNS))
            and [s["label"] for s in v["stress"]] == list(LABELS), "All designs")
    for rec in v["paths"]+v["stress"]:
        item = bank[rec["label"]]
        require(rec["policy"] == item["policy"] and rec["correction"] == item["file"]
                and len(bytes.fromhex(rec["archive"])) == 32, "Candidate identity")
    for h in v["paths"]:
        n, t, _ = jc.DRAWS[h["design"]]
        passed = h["peak"] <= 1.e-8 and h["floor"] > 0 and h["settlement"] <= 1.e-12
        require(h["training"] == bank[h["label"]]["prior"] and h["rule"] == "expanded"
                and h["s"] == 4 and h["ratio"] is None and h["points"] == n*t and h["paths"] == n
                and 0 <= h["complete"] <= h["through60"] <= n and 0 <= h["balance"] < 1.e-12
                and n-h["complete"] <= h["failures"] <= (n-h["complete"])*t
                and (h["failures"] == 0) == passed == (h["first"] is None)
                and (passed or 0 <= h["first"] < t)
                and (h["through60"] == n) == (passed or h["first"] >= 60)
                and 0 <= h["plan_check"] <= h["peak"] and 0 <= h["settlement"] <= h["peak"],
                "Complete history totals")
        close(h["link"], jc.RHO[h["label"]]*np.sqrt(h["k"]*4*P/Q), 1.e-13)
    for s in v["stress"]:
        old = grid[s["label"]]
        previous = old["by_arm"]["failed"]
        require(sum(previous) == old["failed"] == s["before"]
                and s["states"] == len(DATES)*2048 == 20480 and len(s["by_arm"]) == 8
                and s["after"] == sum(s["by_arm"]) == s["new"]+s["remained"]
                and (s["after"] == 0) == (s["peak"] <= 1.e-8 and s["floor"] > 0 and s["cash"] <= 1.e-12)
                and 0 <= s["cash"] <= s["peak"], "Pressure grid totals")
        counts = list(zip(previous, s["by_arm"], strict=True))
        require(sum(max(0, a+b-2560) for a, b in counts) <= s["remained"]
                <= sum(min(a, b) for a, b in counts), "Before/after pairing")
    ledgers = {"paths.csv", "grid.csv"}
    if any(h["failures"] for h in v["paths"]):
        ledgers.add("failures.csv")
    require(set(v["local_sha256"]) == ledgers, "All applicable ledgers")
    return v


def material(z, m):
    """Recreate the report's maximum; separately check shares, rates and raw marginal cost."""
    delta = []
    def error(x, y):
        delta.append(float(np.max(abs(x-y))))
    x = z["state"]
    error(z["q"], z["q_sc"]+z["q_mica"]+z["q_salt"])
    fee, weights, pressure = 0., [], []
    expected = .5*(.75*x[..., 19]+z["client"]+z["earmarked"])
    dedicated = .5*x[0, 0, 5]*(.75+.25/.99)/Q*m.mix
    own_share = m.shares-dedicated
    close(own_share, m.other, 1.e-14)
    for i, k in enumerate(ROUTES):
        own, tolled, act, rate = (z[f"{v}_{k}"] for v in ("own", "toll", "a", "rate"))
        close(act[:-1], x[1:, :, 20+i])
        close(tolled, expected*m.mix[i])
        lower = np.minimum(own, tolled)
        upper = np.minimum(own_share[i]*act*m.usable-own, dedicated[i]*act*m.usable-tolled)
        require(min(lower.min(), upper.min()) > 0, "Six active cells and slack")
        error(z["q_"+k], own+tolled)
        error(own, m.other[i]*act*rate)
        weights.append(act*own_share[i]/m.slopes[i])
        if i == 2:
            break
        before, arrived, used, after, rho = (z[f"{v}_{k}"] for v in
                                             ("opening", "arrivals", "use", "reserve", "pressure"))
        close(before, x[..., 25+i])
        close(z["reserve_level_"+k], 1+after)
        require(min(arrived.min(), used.min(), (1+after).min()) > 0, "Positive inputs")
        close(used*own_share[i]*Q, own)
        error(own, used*m.feed0[i])
        error(before+arrived-used, after)
        error(before[1:], after[:-1])
        error(rho, P*(arrived-1.))
        pressure.append(rho)
        fee += .5*((arrived-1.)*rho+P*after**2)*m.feed0[i]
    error(fee, z["raw_cost"])
    close(z["raw_raise"], (weights[0]*pressure[0]+weights[1]*pressure[1])/sum(weights))
    require(max(delta) < 1.e-12, "Material discrepancy")
    return max(delta)


def bonds(z, m):
    """Recover the wage from the archived CES identity, then check W, D, F.

    I follows from bond clearing. Do not use current futures when settling
    inherited positions. This only uses the realized child's bond coordinates.
    """
    x, p = z["state"], m.p
    price, ds = z["spot"], z["ds"]
    weight = 1/(1+(1-p.omega_bar)/p.omega_bar*np.exp(-x[..., 0]))
    revenue = price*ds/p.alpha_s
    coeff = revenue/(p.ab*p.fixed_factor**p.phi*(p.labor_share*revenue)**p.labor_share
                     *ds**p.alpha_s*x[..., 19]**p.alpha_c)
    exponent = 1-p.epsilon
    target = (1+z["ces"])**exponent
    w = np.full_like(price, m.c0.wage)
    for _ in range(6):
        a = (1-weight)*(w/p.a0)**exponent
        b = weight*(coeff*w**p.labor_share)**exponent
        w *= np.exp((target-a-b)/(exponent*(a+p.labor_share*b)))
    close((1-weight)*(w/p.a0)**exponent+weight*(coeff*w**p.labor_share)**exponent, target)
    nd = p.labor_share*revenue/w
    y = revenue*(coeff*w**p.labor_share)**(p.epsilon-1)/weight
    nw = z["q"]/p.al+nd+(1-weight)*(w/p.a0)**(-p.epsilon)*y/p.a0
    close(w-p.labor_weight*nw**p.labor_elasticity_power*z["consumption"][..., 0]**p.gamma[0], z["labor"])
    old = x[..., 11:14]
    old_h = x[..., 14:16]
    settle = (price-x[..., 16])[..., None]*np.concatenate((old_h, -old_h.sum(-1, keepdims=True)), axis=-1)
    close(settle.sum(-1), np.zeros_like(price), 1.e-14)
    close(z["h"].sum(-1), np.zeros_like(price), 1.e-14)
    # Rebuild the posted service fee from dedicated rates and the brine cell.
    toll = z["toll_sc"]+z["toll_mica"]+z["toll_salt"]
    avg = sum(z["toll_"+k]/(m.ded*z["a_"+k]) for k in ROUTES)
    slope = p.alpha_q*m.b*(Q/m.A)**(m.b-1)
    spread = slope*(avg-z["rate_salt"])+m.xi*(toll-m.theta*z["q"])
    point = price+.5*spread
    advance = point-m.share*m.u*z["hurry"]+p.storage_linear
    invoices = price*ds+point*.75*x[..., 19]+advance*(z["client"]+z["earmarked"])
    d = revenue*(1-p.labor_share)-invoices-.5*p.adjustment_c*(z["c"]-x[..., 5])**2+settle[..., 1]
    # Budget residual equals expenditure less income.
    cash = np.stack((w*nw, d, settle[..., 2]), axis=-1)
    owned = np.stack((old[..., 0], old[..., 2], -old.sum(-1)), axis=-1)
    lhs = (owned+cash-z["consumption"][..., [0, 2, 3]]+z["budget"])/z["bond_price"][..., None]
    close(lhs[:-1], owned[1:], 3.e-12)


def history(folder, label, design, m, policy, signature):
    root = folder/label/design
    audit = read(root/"audit.json")
    meta = audit["meta"]
    n, T, _ = jc.DRAWS[design]
    require(meta["sha256_lf"] == signature and meta["plan"] == rep.sp.PLAN
            and (meta["s"], meta["label"], meta["design"]) == (4, label, design)
            and (meta["policy"], meta["correction"], meta["training_rows"]) ==
                (policy["policy"], policy["file"], policy["prior"])
            and len(audit["blocks"])*12 == T, "Frozen policy or block list")
    rec = dict(rule="expanded", s=4, label=label, design=design, archive=digest(root/"audit.json"),
               policy=policy["policy"], correction=policy["file"], training=policy["prior"], ratio=None,
               k=meta["k"], h=meta["kI"], link=meta["interaction"])
    close([rec["k"], rec["h"], rec["link"]], [m.k, m.kI, m.link], 1.e-14)
    parts, failures, peaks = [], [], []
    child = None
    for t, block in zip(range(0, T, 12), audit["blocks"], strict=True):
        file = root/f"t{t}.npz"
        require(block["time"] == t and block["sha"] == digest(file)
                and read(file.with_suffix(".json")) == dict(block, input=meta), "Block provenance")
        with np.load(file, allow_pickle=False) as data:
            z = dict(data)
        ok, binding, check = jc.verify_raw(z, rec, n)
        peaks.append(check)
        require(block["peak"] == z["peak"].max() and block["failures"] == int((~ok).sum()), "Block counts")
        if child is not None:
            np.testing.assert_array_equal(z["state"][0], child)
        child = z.pop("last")
        raw, cols = z.pop("raw"), z.pop("labels").tolist()
        z["ces"] = raw[..., cols.index("E37.CES_price_index")].copy()
        z["labor"] = raw[..., cols.index("E34.labor_supply")].copy()
        z["budget"] = raw[..., [cols.index("E33.budget_"+k) for k in "WDF"]]
        require(all(np.isfinite(x).all() for x in z.values()), "Finite archive")
        for dt, path in np.argwhere(~ok):
            failures.append(dict(rule="expanded", s=4, label=label, design=design,
                                 path=int(path), t=int(t+dt), peak=float(z["peak"][dt, path]),
                                 binding=str(binding[dt, path]), floor=float(z["floor"][dt, path]),
                                 shock=int(z["sign"][dt, path])))
        parts.append(z)
    np.testing.assert_array_equal(child, parts[-1]["state"][-1])
    z = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    jc.transitions(z, rec)
    expected = m.center.copy()
    expected[14:16] = POSITIONS[label]
    close(z["state"][0, :, 4:], np.broadcast_to(expected[4:], (n, 23)), 1.e-13)
    gap = material(z, m)
    bonds(z, m)
    ok = z["passed"]
    rec.update(points=n*T, paths=n, complete=int(ok.all(0).sum()), failures=len(failures),
               first=min((row["t"] for row in failures), default=None),
               peak=float(z["peak"].max()), plan_check=float(max(peaks)), floor=float(z["floor"].min()),
               settlement=float(z["settlement"].max()), through60=int(ok[:60].all(0).sum()), balance=gap)
    return rec, failures


def baseline_signs(t):
    tape = np.random.default_rng(202612250001).integers(16, size=(16, 119))
    order = np.array(list(product((-1., 1.), repeat=4)))*[.0025, .01, .01, .01]
    x = order.copy()
    lag, impulse = np.zeros(16), order[:, 0]
    for tau in range(1, t+1):
        x *= [.8, .75, .7, .8]
        x[:, 0] += 2*impulse+lag
        if tau == t:
            return x[:, None]+order[None], x[:, 0], impulse
        current = order[tape[:, tau-1]]
        x += current
        lag, impulse = impulse, current[:, 0]
    raise ValueError("Positive branch date required")


def check_arms(x, t):
    require(x.shape == (8, 16, 16, 27) and np.isfinite(x).all(), "All arms and signs")
    # Recover the common unperturbed centre from the two unfunded half-percent arms.
    y = (x[0]+x[1])*.5
    close(x, ii.initial(y), 1.e-14)
    require(x[..., 18].min() > 0., "Perturbed stocks")
    early, known, impulse = baseline_signs(t)
    close(y[..., :4], early, 1.e-14)
    close(y[..., 4:], np.broadcast_to(y[:, :1, 4:], (16, 16, 23)), 1.e-14)
    close(y[:, 0, 23], known, 1.e-14)
    close(y[:, 0, 24], impulse, 1.e-14)


def pressure(path, old, state, t):
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    cols = z.pop("columns").tolist()
    require(sha256("\n".join(cols).encode()).hexdigest() == jc.RAW_SHA, "Original 560 equations")
    x = z["state"]
    if state is None:
        check_arms(x, t)
    else:
        np.testing.assert_array_equal(x, state)
    shape = (8, 16, 16)
    require(all(z[k].shape == shape and np.isfinite(z[k]).all()
                for k in ii.FIELDS+["expected_miss", "forecast", "floor", "peak", "settlement"]),
            "Complete stress archive")
    summary = dict(peak=float(z["peak"].max()), floor=float(z["floor"].min()),
                   cash=float(z["settlement"].max()))
    summary["bad"] = int(np.count_nonzero((z["floor"] <= 0.) | (z["settlement"] > 1.e-12)
                                          | (z["peak"] > 1.e-8)))
    if old is not None:
        require(dict(summary, file=digest(path)) == old, "Reproduced #269 diagnostics")
    failed = ii.audit(z, cols, summary, shape)
    close(z["basis"], z["forward"]-z["spot"])
    close(z["expectation"], z["planned"]+z["expected_miss"])
    close(z["q"]+.99*x[..., 18], z["ds"]+.75*x[..., 19]+z["physical"])
    return x, failed, summary


def grid_block(source, folder, label, t, ref, meta):
    path = source/("s4_"+label)/f"t{t}.npz"
    file = folder/label/path.name
    prior = ref["audit"]["dates"][str(t)]
    signed = read(file.with_suffix(".json"))
    require(digest(path) == prior["file"] and
            signed == dict(meta=meta, file=digest(file), source=prior["file"], t=t), "Hash chain")
    x, prev, _ = pressure(path, prior, None, t)
    _, now, stats = pressure(file, None, x, t)
    stats.pop("bad")
    transition = np.bincount((2*prev.astype(int)+now).ravel(), minlength=4)
    rec = dict(t=t, file=signed["file"], **stats, before=int(transition[2]+transition[3]),
               after=int(transition[1]+transition[3]), new=int(transition[1]), remained=int(transition[3]),
               by_arm=np.count_nonzero(now, axis=(1, 2)).tolist())
    return rec, np.count_nonzero(prev, axis=(1, 2))


def metadata(label, policy, signature):
    return dict(plan=rep.end.PLAN, label=label, policy=policy["policy"], sample=policy["prior"],
                correction=policy["file"], sha256_lf=signature)


def grid_case(source, folder, label, bank, ref, signature):
    original = source/("s4_"+label)
    require(read(original/"audit.json") == ref["audit"], "Original archive")
    index = folder/label/"index.json"
    manifest = read(index)
    meta = metadata(label, bank, signature)
    require(manifest["meta"] == meta, "New archive metadata")
    rows, before = zip(*(grid_block(source, folder, label, t, ref, meta) for t in DATES))
    require(list(rows) == manifest["blocks"] and np.sum(before, 0).tolist() == ref["by_arm"]["failed"],
            "Every checkpoint, arm and date")
    counts = {k: sum(row[k] for row in rows) for k in ("before", "after", "new", "remained")}
    return dict(label=label, archive=digest(index), policy=bank["policy"], correction=bank["file"],
                states=8*16*16*len(rows), **counts, peak=max(r["peak"] for r in rows),
                floor=min(r["floor"] for r in rows), cash=max(r["cash"] for r in rows),
                by_arm=np.sum([r["by_arm"] for r in rows], 0).tolist())


def ledger(rows):
    # Rebuild the CSV from the archives; no path to a separate summary folder needed.
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return sha256(stream.getvalue().encode("utf-8-sig")).hexdigest()


def histories(folder, bank):
    blocks, flags = [], []
    sig = fingerprints(rep.sp.FILES)
    for label in LABELS:
        model = rep.sp.rp.jp.ja.Joint(dict(s=4, label=label))
        for design in DESIGNS:
            h, bad = history(folder, label, design, model, bank[label], sig)
            blocks.append(h)
            flags.extend(bad)
    return blocks, flags


def local(folder, original, repeat):
    v = public()
    bank, source = references()
    data, flags = histories(folder, bank)
    require(v["paths"] == data, "All 28,800 historical results")
    sig = fingerprints(rep.end.FILES)
    cases = [grid_case(original, repeat, label, bank[label], source[label], sig) for label in LABELS]
    require(v["stress"] == cases, "Matched results for all 61,440 points")
    checks = {"paths.csv": ledger(data), "grid.csv": ledger(cases)}
    if flags:
        checks["failures.csv"] = ledger(flags)
    require(checks == v["local_sha256"], "Reconstructed CSV checksums, including all failures")
    print("Verified six histories, 28,800 dates and 61,440 paired stress points")


class Repeat(unittest.TestCase):
    def test_certificate(self):
        public()

    def test_threshold_edges(self):
        valid = dict(peak=1.e-8, floor=1.e-16, settlement=1.e-12, count=0)
        rep.limits(valid, "count")
        for k, v in (("peak", np.nextafter(1.e-8, np.inf)), ("floor", 0.),
                     ("settlement", np.nextafter(1.e-12, np.inf))):
            invalid = dict(valid, **{k: v})
            with self.assertRaises(ValueError):
                rep.limits(invalid, "count")
            rep.limits(dict(invalid, count=1), "count")

    def test_perturbations(self):
        point = np.zeros((16, 16, 27))
        point[..., 18] = .1
        point[..., :4], point[:, :, 23], point[:, :, 24] = [
            z if z.ndim > 1 else z[:, None] for z in baseline_signs(DATES[0])]
        test = ii.initial(point)
        check_arms(test, DATES[0])
        test[7, 9, 13, 12] += 1.e-8
        with self.assertRaises(AssertionError):
            check_arms(test, DATES[0])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
