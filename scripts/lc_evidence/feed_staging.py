"""A change in the required readiness date moves actual production, not the deposit.

This isolated local experiment differentiates the *contractual fraction* needed in
stock the month before the due date. Contract requirements are announced before
new orders. The previously prepared stock remains predetermined.
"""
import argparse
from copy import copy
from pathlib import Path

import numpy as np

from . import feed_frontier as ff
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require,
                     write_json)

fr, qa = ff.fr, ff.qa
OUT = VERIFY / "lc_evidence_feed_staging_20261223.json"
FILES = [*ff.FILES, ff.OUT, Path(__file__).resolve()]
PLAN = dict(lead=[0, 1, 2, 3], duration=[1, 3, 6, 12], size=.01, dates=qa.PERIODS,
            points=fr.POINTS, labels=fr.fa.LABELS, targets=ff.SETS,
            timing="First production month since announcement, length in months. Net fraction, +1 pp. "
                   "No new physical supply, cancellation, price lock, or extra prepayment inferred.",
            benchmark="All 83 independent news columns, with and without 16 additional schedule signals.")
SC = [(k, n) for k in PLAN["lead"] for n in PLAN["duration"]]


def calendar():
    d = np.zeros((69, len(SC), 2))
    for i, (first, length) in enumerate(SC):
        d[first:first + length, i, 0] = PLAN["size"]
    d[1:, :, 1] = d[:-1, :, 0]
    return d


def decode(a, v, d):
    """Reuse the exact dispatch solution for X, then restore end use to true due quantity L."""
    m = a.m
    x = a.center + m.scale * v[:, :m.ns]
    y = m.positive_anchor * np.exp(v[:, m.ns:])
    ec, ep = m.e + d.T
    require(max(ec.real.max(), ep.real.max()) < 1 and min(ec.real.min(), ep.real.min()) > 0, "Shares")
    # The base recovery accepts a single e. A temporary L* makes (1-e_t)L* = (1-e_{t-1})L.
    # Changing L* affects final production and wages but not physical procurement X.
    alt = object.__new__(type(m))
    alt.__dict__.update(vars(m))
    alt.base_model = copy(m.base_model)
    alt.base_model.e = ec
    tmp = x.astype(np.result_type(x, d), copy=True)
    tmp[:, 19] *= (1 - ep) / (1 - ec)
    h = np.broadcast_to(a.hedge, (len(x), 3))
    z = alt.recover(tmp, y.astype(tmp.dtype, copy=False), h)
    p = m.p
    r = (x[:, 19] / tmp[:, 19])**p.alpha_c
    weight = r**(1 - p.epsilon)
    extra = (weight - 1) * z["n0"]
    transfer = z["w"] * extra / z["bond_price"]
    z["yb"] *= r
    z["pb"] /= r
    z["nw"] += extra
    for k in ("output", "n0", "y0"):
        z[k] *= weight
    z["raw_bond_sum"] += transfer
    z["next_bonds"][:, 0] += transfer
    z["next_bonds"][:, 3] -= transfer
    z["due"] = x[:, 19].copy()
    z["physical_delivery"] = z["ds"] + z["due"]
    z["readiness"] = ec
    return x, z


def conditions(a, x, z, f, scaled):
    m = a.m
    eq = m.conditions(x, z, {k: u[:, None] for k, u in f.items()}, scaled, np.ones(1)).reshape(len(x), -1)
    sdf = m.p.beta * (f["consumption"][:, 2] / z["consumption"][:, 2])**(-m.p.gamma[2])
    s = m.pref if scaled else 1.
    diff = z["advance_price"] / m.loss - sdf * f["point_price"]
    eq[:, 20] += (z["readiness"] - m.e) * diff / s
    independent = z["shadow_due"] + z["readiness"] * z["advance_price"] / m.loss - sdf * (
        m.p.alpha_c * f["pb"] * f["yb"] / f["due"] - (1 - z["readiness"]) * f["point_price"])
    gap = eq[:, 20] * s - independent
    require(np.max(abs(gap)) < 1.e-11 and np.max(abs(gap.imag)) < 1.e-11 * qa.path.STEP, "Due FOC")
    return eq


def derivatives(a):
    h = 1j * qa.path.STEP
    d = h * np.eye(2)
    v = np.zeros((2, a.width), dtype=complex)
    x, z = decode(a, v, d)
    _, b = decode(a, v, 0 * d)
    j = dict(a.J)
    def diff(r):
        return r.imag.T / qa.path.STEP
    j.update(fd=diff(conditions(a, x, z, b, True))[a.keep],
             fdp=diff(conditions(a, x, b, z, True))[a.keep],
             td=diff(a.transition(x, z)),
             obs=np.column_stack([a.J["obs"][:, :a.width], diff(fr.fa.observables(z))]))
    return j


def solve(a):
    j, d = derivatives(a), calendar()
    v, y = fr.solve(a, j, d)
    # The parent's solve injects four native impulses at date zero. Remove
    # them linearly to isolate the new schedules even for the first columns.
    v0, y0 = fr.solve(a, j, 0 * d)
    return j, v - v0, y - y0


def check(a, j, v, y):
    d, m = calendar(), a.m
    n = d.shape[1]
    rhs = np.zeros_like(v)
    rhs[1:, :, :m.ns] = d[:-1] @ j["td"].T
    rhs[:-1, :, m.ns:] = -d[:-1] @ j["fd"].T - d[1:] @ j["fdp"].T
    vec = a.factor(68).solve(rhs.transpose(0, 2, 1).reshape(-1, n))
    gap = qa.path.gap
    err = dict(stacked=gap(vec.reshape(69, a.width, n).transpose(0, 2, 1) - v),
               quote=gap(y[:-1, :, 4] - y[1:, :, 0]))
    h = qa.path.STEP
    x, z = decode(a, 1j * h * v.reshape(-1, a.width), 1j * h * d.reshape(-1, 2))
    before = {k: t[:-n] for k, t in z.items()}
    after = {k: t[n:] for k, t in z.items()}
    eq = conditions(a, x[:-n], before, after, False)
    err.update(raw=gap(eq.imag / h), series=gap(fr.fa.observables(z).imag / h - y.reshape(len(x), -1)),
               link=gap((a.transition(x, z)[:-n].imag / h) - v[1:, :, :m.ns].reshape(-1, m.ns)))
    E = z["earmarked"] + z["client"]
    ep = d[:, :, 1].ravel() * (1j * h) + m.e
    # Verify end use, free+assigned stock, physical conversion, and delivery across dates.
    p = m.p
    checks = [E - z["readiness"] * z["due_next"] / m.loss,
              z["batch_new"] - E - (1 - ep) * z["due"], z["physical"] - E - z["inv"],
              z["due"][n:] - z["due_next"][:-n],
              z["q"][n:] + m.loss * z["physical"][:-n] - z["physical"][n:] - z["physical_delivery"][n:],
              z["yb"] - p.ab * p.fixed_factor**p.phi * z["nd"]**p.labor_share *
              z["ds"]**p.alpha_s * z["due"]**p.alpha_c, z["q"] - sum(z["q_" + k] for k in fr.on.ROUTES)]
    err["goods"] = max(max(gap(t.imag / h), gap(t.real)) for t in checks)
    require(max(err.values()) < 1.e-8, f"Local conditions {err}")
    return err


def combined(a):
    j, v, y = solve(a)
    base, obs = fr.solve(a, fr.derivatives(a), fr.forcing())
    vv, yy = np.concatenate([base, v], axis=1), np.concatenate([obs, y], axis=1)
    r, H = ff.terms(a, vv, yy)
    return dict(checks=check(a, j, v, y), H=H[:, 83:].tolist(), r=r[83:].tolist(),
                windows={}, responses=y[:, :, fr.KEEP].transpose(1, 0, 2).tolist()), y


def assess(rec, w, name, ref, src, data, ceilings, new):
    g0, t = ff.prepare(w, name, data, src)
    z = rec["windows"][w]
    g = np.vstack([g0, z["moments"]])
    C, v = ff.compile_window(dict(H=np.column_stack([ref["H"], rec["H"]]),
                                  r=ref["r"] + rec["r"]), g)
    if new:
        z["bounds"] = {}
    for target in ("routes", "warehouse", "basis", "joint", "monthly_joint"):
        if target == "monthly_joint":
            eq = ff.rows(g, np.array(data["sessions"][w]["monthly"][-1]), ff.SETS["joint"])
        else:
            eq = ff.rows(g, t, ff.SETS[target])
        if new:
            z["bounds"][target] = {}
        b = z["bounds"][target]
        last = -1.
        for key, c in ceilings.items():
            prob = ff.assembled(eq, C, v, c)
            if new:
                b[key] = ff.result(*prob)
            x, err = ff.assess(b[key], *prob)
            require(x[-1] >= last - 1.e-8, "Nested capacity")
            last = x[-1]
            if target != "monthly_joint":
                old = ref["windows"][w]["all"][target]["errors"][key]["value"]
                require(last <= old + 1.e-8, "Adding schedules may not shrink the set")
        if target == "routes" and b["free"]["value"] < 1.e-9:
            prob = ff.exact(eq, C, v)
            if new:
                b["floor"] = ff.result(*prob)
            ff.assess(b["floor"], *prob)
    return z


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and list(v["cases"]) == list(fr.CASES), "Scope")
    ref = read(ff.OUT)
    check_hashes(ref, ff.FILES)
    data, src, ceilings = ff.sources()
    for name, rec in v["cases"].items():
        require(max(rec["checks"].values()) < 1.e-8 and list(rec["windows"]) == list(qa.PERIODS), "Checks")
        close(abs(np.array(rec["H"]).sum(0)).max(), 0., 1.e-10)
        y = np.array(rec["responses"])
        require(y.shape == (len(SC), 69, len(fr.KEEP)) and np.isfinite(y).all(), "Responses")
        for w, dates in qa.PERIODS.items():
            assess(rec, w, name, ref["cases"][name], src, data, ceilings, False)
    return v


def run(out):
    private_directory(out)
    data, src, ceilings = ff.sources()
    ref = read(ff.OUT)
    check_hashes(ref, ff.FILES)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    results = []
    for name, args in fr.CASES.items():
        a = fr.fa.Access(*args)
        rec, y = combined(a)
        v["cases"][name] = rec
        for w, dates in qa.PERIODS.items():
            g = fr.am.moments(y[:, :, :13].transpose(0, 2, 1), dates)
            rec["windows"][w] = dict(moments=g.tolist())
            check_win = assess(rec, w, name, ref["cases"][name], src, data, ceilings, True)
            for key, scores in check_win["bounds"].items():
                results.append(dict(name=name, window=w, test=key, **{k: scores[k]["value"] for k in ceilings},
                                    min_contract=scores.get("floor", {}).get("value")))
        print(name, max(rec["checks"].values()), check_win["bounds"]["joint"]["free"]["value"], flush=True)
    return finish(out, validate(v), {"window.csv": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--publish", action="store_true")
    cfg = p.parse_args()
    report = run(cfg.out)
    if cfg.publish:
        write_json(OUT, report)
