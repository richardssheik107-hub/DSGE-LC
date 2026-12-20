"""Physical one-month price locks and exchange positions in the frozen R7 economy."""
import argparse
from pathlib import Path

import numpy as np

from . import operations_risk as risk
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

OUT = VERIFY / "lc_evidence_lock_equivalence_20261220.json"
FILES = [*risk.FILES, risk.OUT, Path(__file__).resolve()]
DESIGN = dict(baseline="d6123cfb6619edefc4ca1288eb01f9099e616a17", case=10, policy="R7",
              paths=8, months=69, seed=20261221046, branches=16, fractions=[0., .5, 1.],
              counterexample=[0, 0], raw=1e-8, accounting=1e-12, equivalence=1e-10)
TAGS = ("spot", "forward", "q", "inv", "c", "consumption", "next_bonds", "planned", "j")


def shift(positions, lots):
    """Economic positions to exchange positions. Supply negative lots for the inverse."""
    moved = np.array(positions, dtype=float, copy=True)
    moved[..., 0] += lots
    moved[..., 1] -= lots
    return moved


def locked(m, policy, x, share):
    """Translate inherited positions, apply frozen R7 and rebuild today's *actual* books."""
    require(0 <= share <= 1, "Lock fraction")
    effective = x.copy()
    effective[:, m.hslice] = shift(x[:, m.hslice], -share*x[:, 5])
    z = policy(effective)
    if share == 0:
        return z
    h = shift(z["h"], share*z["c"])
    y = np.column_stack([z[k] for k in ("q", "j", "c", "w", "spot", "forward", "bond_price",
                                        "consumption", "shadow", "planned", "inv")])
    a = m.recover(x, y, h)
    # m.recover charges spot for all deliveries. Credit seller, debit buyer
    # for the difference. Reconstruct each owner's next assets, not R7's bonds.
    receipt = share*x[:, 5]*(x[:, m.findex]-a["spot"])
    a["next_bonds"][:, 1] += receipt/a["bond_price"]
    a["next_bonds"][:, 2] -= receipt/a["bond_price"]
    a["settlement_error"] = z["settlement_error"]
    return a


def peak(a):
    return float(np.max(np.abs(a)))


def accounts(m, x, a, share):
    """Independent invoices and four budgets. No price lock enters final resources."""
    old = x[:, m.hslice]
    old = np.column_stack([old, -old.sum(axis=1)])
    paid = old*(a["spot"]-x[:, m.findex])[:, None]
    unit = (1-share)*a["spot"] + share*x[:, m.findex]
    receipts = (a["delivered"]-x[:, 5])*a["spot"] + unit*x[:, 5]
    payments = a["ds"]*a["spot"] + unit*x[:, 5]
    costs = a["cq"] + a["cj"] + a["storage"] + a["extra"]
    cash = np.column_stack([
        a["w"]*a["nw"], receipts-costs-a["w"]*a["q"]/m.p.al,
        a["pb"]*a["yb"]-payments-a["ac"]-a["w"]*a["nd"], np.zeros(len(x))])
    cash[:, 1:] += paid
    b = x[:, m.bslice]
    error = (a["consumption"] + a["bond_price"][:, None]*a["next_bonds"]
             - np.column_stack([b, -b.sum(axis=1)]) - cash)
    resource = a["output"]-a["consumption"].sum(axis=1)-costs-a["ac"]
    identity = max(peak(receipts-payments), peak(paid.sum(axis=1)), peak(a["h"].sum(axis=1)))
    return dict(budget=peak(error), resource=peak(resource), clearing=identity)


def check(m, x, z, y, g, share):
    """Recheck 44f at exchange holdings, replacing the invoice and E23."""
    def cached(states):
        # Exactly the two batches required by the unmodified branch evaluator.
        if np.array_equal(states, x):
            return z
        require(np.array_equal(states, y), "Wrong branch inputs")
        return g

    tests = list(risk.au.audit(m, x, cached))
    n, b = len(x), m.branch_count
    price = g["spot"].reshape(n, b)
    c = z["c"][:, None]
    weight = m.prob*m.p.beta*(g["consumption"][:, 2].reshape(n, b) /
                             z["consumption"][:, 2, None])**-m.p.gamma[2]
    revenue = (g["pb"]*g["yb"]).reshape(n, b)
    value = m.p.alpha_c*revenue/c + m.p.adjustment_c*(g["c"].reshape(n, b)-c)
    invoice = (1-share)*price + share*z["forward"][:, None]
    gap = m.p.adjustment_c*(z["c"]-x[:, 5]) - (weight*(value-invoice)).sum(axis=1)
    for i, t in enumerate(tests):
        r = t["raw"]
        # Before this correction the old code charges P_t for the old invoice.
        plus = share*x[i, 5]*(x[i, m.findex]-z["spot"][i])
        r["E33.budget_I"] -= plus
        r["E33.budget_D"] += plus
        err = gap[i]-r["E23.procurement_foc"]+share*r["E22.futures_D"]
        r["E23.procurement_foc"] = gap[i]
        r["identity"] = err
        t["peak"] = peak(list(r.values()))
        t["binding"] = max(r, key=lambda name: abs(r[name]))
    return tests


def compare(m, baseline, actual, share):
    x, z = actual
    x0, ref = baseline
    exposure = shift(z["h"], -share*z["c"])
    restored = x.copy()
    restored[:, m.hslice] = shift(x[:, m.hslice], -share*x[:, 5])
    return dict(state=peak(restored-x0), effective=peak(exposure-ref["h"]),
                financial=peak(z["h"][:, 2]-ref["h"][:, 2]),
                **{k: peak(z[k]-ref[k]) for k in TAGS})


def span(q, surprise, forward):
    """Necessary replication test, allowing any strike and any initial bond transfer.

    Subtract the average futures quote from F' to avoid large nearly equal
    numbers in the small portable Gram certificate. This only changes the
    unrestricted coefficient on q'. All columns are normalized for the solve.
    """
    price = q*(forward-forward.mean())
    a = np.column_stack([np.ones_like(q), surprise, q-q.mean()])
    scales = np.linalg.norm(a, axis=0)
    require(min(scales) > 0, "Degenerate test columns")
    a /= scales
    weights, _, rank, s = np.linalg.lstsq(a, price, rcond=None)
    require(rank == 3, "Rank of replication instruments")
    gap = price-a@weights
    block = np.column_stack([a, price])
    return dict(n=len(q), gram=(block.T@block).tolist(), weights=weights.tolist(),
                min_singular=float(min(s)), rms=float(np.sqrt(np.mean(gap**2))),
                orthogonality=peak(a.T@gap), maximum=peak(gap))


def two_month(m, f, z, y, g):
    """Path zero at t=0, all 16 possible t+1 states, 16 t+2 prices per state."""
    k = m.branch_count
    y = y[:k]
    g = {j: v[:k] for j, v in g.items()}
    second = f(m.successors(y, g).reshape(-1, m.ns))
    prices = second["spot"]
    proposal = span(g["bond_price"], g["spot"]-z["forward"][0], g["forward"])
    tree = list(risk.au.audit(m, y, f))
    # Marginal quotes at the *old* allocation. Only I and D enter this check.
    def discounted(node, horizon, prob):
        ratio = node["consumption"][:, 1:3]/z["consumption"][0, 1:3]
        return (prob[:, None]*m.p.beta**horizon*ratio**-np.array(m.p.gamma[1:3])).T

    w = discounted(second, 2, np.outer(m.prob, m.prob).ravel())
    direct = (w@prices)/w.sum(axis=1)
    v = discounted(g, 1, m.prob)
    recursive = (v@(g["bond_price"]*g["forward"]))/(v@g["bond_price"])
    proposal.update(direct=direct.tolist(), recursive=recursive.tolist(), spread=float(direct[1]-direct[0]))
    proposal.update(next_level=risk.summarize([dict(t, path=i, time=1) for i, t in enumerate(tree)]),
                    second_branches=len(prices), min_range=float(min(np.ptp(prices.reshape(k, k), axis=1))))
    return proposal


def maxima(stats, key, values):
    require(np.isfinite(list(values.values())).all(), "Nonfinite diagnostic")
    dest = stats.setdefault(key, {})
    for k, v in values.items():
        dest[k] = max(dest.get(k, 0.), v)


def experiment(m, policy, tape):
    n, T = tape.shape
    k = m.branch_count
    starts = np.tile(m.base, (n, 1))
    starts[:, :4] += m.eps[tape[:, 0]]*np.array(m.p.shock_scales)
    series, stats, states = [], {}, {}
    for a in DESIGN["fractions"]:
        stats[a] = dict(fraction=a, failed=0)
        x = states[a] = starts.copy()
        x[:, m.hslice] = shift(starts[:, m.hslice], a*starts[:, 5])
    for t in range(T):
        for a, result in stats.items():
            x = states[a]
            z = locked(m, policy, x, a)
            y = m.successors(x, z).reshape(-1, m.ns)
            g = locked(m, policy, y, a)
            if a == 0:
                benchmark = [(x, z), (y, g)]
                if t == 0:
                    witness = two_month(m, policy, z, y, g)
            for reference, current in zip(benchmark, [(x, z), (y, g)], strict=True):
                maxima(result, "difference", compare(m, reference, current, a))
                maxima(result, "ledger", accounts(m, *current, a))
            tests = check(m, x, z, y, g, a)
            prices = g["spot"].reshape(n, k)
            premium = prices@m.prob-z["forward"]
            payoff = prices-z["forward"][:, None]
            transfer = -a*z["c"][:, None]*payoff
            exchange = (z["h"]-benchmark[0][1]["h"])[:, None, :]*payoff[:, :, None]
            maxima(result, "offset", dict(seller=peak(transfer+exchange[:, :, 0]),
                                          buyer=peak(transfer-exchange[:, :, 1])))
            if a == 0:
                base_premium = premium
            maxima(result, "difference", dict(premium=peak(premium-base_premium)))
            for i, test in enumerate(tests):
                raw = test["raw"]
                worst = test["peak"]
                failed = (worst > DESIGN["raw"] or test["settlement"] > DESIGN["accounting"] or
                          min(test[j] for j in ("slack", "min_wealth", "min_i", "early")) <= 0)
                result["failed"] += int(failed)
                maxima(result, "foc", dict(E22=peak([raw["E22.futures_I"], raw["E22.futures_D"]]),
                        E23=abs(raw["E23.procurement_foc"]), identity=abs(raw["identity"]),
                        full=worst, settlement=test["settlement"]))
                series.append(dict(fraction=a, path=i, month=t, branch=tape[i, t],
                              P=z["spot"][i], F=z["forward"][i], premium=premium[i], C=z["c"][i],
                              I=z["h"][i, 0], D=z["h"][i, 1], trader=z["h"][i, 2],
                              seller_invoice=a*x[i, 5]*(x[i, m.findex]-z["spot"][i]),
                              max_next_transfer=peak(transfer[i]), E23=raw["E23.procurement_foc"],
                              peak=worst, binding=test["binding"], failed=failed))
            if t+1 < T:
                states[a] = y.reshape(n, k, -1)[np.arange(n), tape[:, t+1]].copy()
        if (t+1) % 12 == 0:
            print("month", t+1, flush=True)
    for a, result in stats.items():
        own = [r for r in series if r["fraction"] == a]
        result.update(nodes=len(own), successors=len(own)*k,
                      means={j: float(np.mean([r[j] for r in own])) for j in ("I", "D", "trader", "C")},
                      invoice=peak([r["seller_invoice"] for r in own]),
                      max_branch_transfer=max(r["max_next_transfer"] for r in own))
    return list(stats.values()), witness, series


def validate(record):
    check_hashes(record, FILES)
    prior = risk.validate(read(risk.OUT))
    require(record["design"] == DESIGN and record["policy"] == prior["weights"]["order7.npz"]
            and all(DESIGN[k] == risk.DESIGN[k] for k in ("case", "paths", "months", "seed")),
            "Changed frozen input")
    groups = record["results"]
    require([t["fraction"] for t in groups] == DESIGN["fractions"], "Wrong scenarios")
    base = groups[0]
    close(base["foc"]["full"], prior["paths"]["R7"]["peak"], 1e-13)
    for t in groups:
        a = t["fraction"]
        require(t["nodes"] == DESIGN["paths"]*DESIGN["months"] and t["failed"] == 0
                and t["successors"] == t["nodes"]*DESIGN["branches"], "Missed branch or failed node")
        for key, names, tol in [
                ("difference", (*TAGS, "premium", "effective", "state", "financial"), DESIGN["equivalence"]),
                ("ledger", ("budget", "resource", "clearing"), DESIGN["raw"]),
                ("offset", ("seller", "buyer"), DESIGN["accounting"]),
                ("foc", ("E22", "E23", "full", "identity", "settlement"), DESIGN["raw"])]:
            require(set(t[key]) == set(names) and all(0 <= v <= tol for v in t[key].values()), key)
        require(max(t["ledger"]["clearing"], t["foc"]["identity"], t["foc"]["settlement"])
                <= DESIGN["accounting"], "Identity or settlement")
        shifts = dict(I=a, D=-a, C=0., trader=0.)
        for k, sign in shifts.items():
            close(t["means"][k], base["means"][k]+sign*base["means"]["C"], DESIGN["equivalence"])
        close(sum(t["means"][k] for k in ("I", "D", "trader")), 0., DESIGN["accounting"])
        require(t["means"]["C"] > 0, "Inactive order")
        for k in ("invoice", "max_branch_transfer"):
            close(t[k], a*groups[-1][k], DESIGN["equivalence"])
            require(t[k] > 0 if a else t[k] == 0., "Invoice change")
    w = record["two_month"]
    g = np.array(w["gram"])
    require(g.shape == (4, 4) and peak(g-g.T) < 1e-12 and np.linalg.eigvalsh(g).min() > 0.,
            "Replication certificate")
    v = np.linalg.solve(g[:3, :3], g[:3, 3])
    close(peak(v-w["weights"]), 0., 1e-12)
    close(np.sqrt(np.linalg.eigvalsh(g[:3, :3]).min()), w["min_singular"], 1e-12)
    close(np.sqrt((g[3, 3]-g[3, :3]@v)/w["n"]), w["rms"], 1e-12)
    require(w["n"] == w["next_level"]["n"] == 16 and w["second_branches"] == 256 and
            w["next_level"]["failed"] == 0 and w["next_level"]["peak"] < DESIGN["raw"] and
            w["min_range"] > DESIGN["raw"] and w["maximum"] >= w["rms"] > DESIGN["raw"] and
            0 <= w["orthogonality"] < DESIGN["accounting"], "Counterexample coverage")
    require(len(w["direct"]) == len(w["recursive"]) == 2, "Owner coverage")
    close(w["spread"], w["direct"][1]-w["direct"][0], 1e-14)
    for a, b in zip(w["direct"], w["recursive"], strict=True):
        require(a > 0, "Strike")
        close(a, b, DESIGN["raw"])
    return record


def run(folder, out):
    file = folder/"order7.npz"
    policy = digest(file)
    prior = risk.validate(read(risk.OUT))
    require(policy == prior["weights"][file.name], "Wrong policy")
    m = risk.jets.load(file)
    f = risk.rat.Frozen(m, True)
    tape = np.random.default_rng(DESIGN["seed"]).integers(16, size=(DESIGN["paths"], DESIGN["months"]))
    directory = private_directory(out)
    results, witness, entries = experiment(m, f, tape)
    require(digest(file) == policy, "Policy changed during run")
    report = dict(sha256_lf=fingerprints(FILES), design=DESIGN, policy=policy,
                  results=results, two_month=witness)
    finish(directory, report, {"exchange.csv": entries})
    return validate(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    opt = cli.parse_args()
    if opt.folder or opt.out or opt.publish:
        require(opt.folder and opt.out, "Both folders needed for a replay")
        rec = run(opt.folder, opt.out)
        if opt.publish:
            write_json(OUT, rec)
    else:
        rec = validate(read(OUT))
    for row in rec["results"]:
        print(row["fraction"], row["means"], row["foc"])
    print("Two-month necessary-condition RMS", rec["two_month"]["rms"])
