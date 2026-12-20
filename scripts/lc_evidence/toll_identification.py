"""When do monthly prices and total output separate the toll share and line-mix cost?"""
import argparse
from pathlib import Path

import numpy as np

from . import batch_grid as grid
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/"lc_evidence_toll_identification_20261220.json"
FILES = [*grid.FILES, grid.OUT, Path(__file__).resolve()]
PLAN = dict(horizon=69, extra=[
    # notice, second, first fraction, routing, alternative fraction
    [0, .25, .50, 1., .80],
    [0, .17, .32, 2.25, .64],
    [1, .35, .60, 2.50, .75],
    [0, .40, .55, 1.96, .77]],
    derivative_points=[0, 1, 2], steps=[.02, .01, .005], relative_rank=1e-6,
    pair_tol=1e-8, finite_difference_tol=1e-6, identity_tol=1e-10, width=1e-12)
FLOORS = ("output", "spot", "material", "due", "new_order", "investment", "stock", "spare",
          "flexible", "early", "own_at_one", "delivery_at_one", "fee_base", "fee_at_one", "fee")


def maximum(x):
    return float(np.max(np.abs(x)))


def key(c):
    return c["notice"], c["second"], c["routing"]*c["processing"]**2


def pairs(src):
    by_key = {}
    duplicates = []
    for item in src["cases"]:
        k = key(item["design"])
        if k not in by_key:
            by_key[k] = item
            continue
        left = by_key[k]
        gap = max(maximum(np.subtract(a[t], b[t])) for t in ("sd", "shape", "contribution")
                  for a, b in zip(left["local"], item["local"], strict=True))
        duplicates.append(dict(ids=[left["id"], item["id"]], product=k[2], gap=gap))
    return duplicates


def designs(src):
    for row in pairs(src):
        if row["product"] > 0:
            i, j = row["ids"]
            yield f"{i}_{j}", src["cases"][i]["design"], src["cases"][j]["design"]
    for n, (notice, second, t, r, u) in enumerate(PLAN["extra"]):
        left = dict(notice=notice, second=second, processing=t, routing=r)
        yield "extra"+str(n), left, dict(left, processing=u, routing=r*(t/u)**2)


def lower(a):
    """Exact minimum of a[0] + a[1:] @ eps over the entire independent sign support."""
    return float(a[0]-abs(a[1:]).sum())


def boundary(price, term):
    """tau * fee = tau * price + term, with a uniformly positive price."""
    require(lower(price) > 0 and lower(price+term) > 0, "Fee bracket")
    if lower(term) >= 0:
        return 0., 0.
    lo, hi = 0., 1.
    while hi-lo > PLAN["width"]:
        mid = (lo+hi)/2
        if lower(mid*price+term) > 0:
            hi = mid
        else:
            lo = mid
    return lo, hi


def physical(m, h):
    """Affine margins on the tangent graph, not certificates for nonlinear paths."""
    s = h["solution"]
    state = np.eye(m.ns, 4)*np.array(m.p.shock_scales)/m.scale[:4]
    history = []
    for _ in range(PLAN["horizon"]):
        history.append(state)
        state = s["transition"]@state
    X = np.stack(history)
    Y = (s["policy"]@X)*m.positive_anchor[None, :, None]
    X = X*m.scale[None, :, None]

    def x(i):
        return np.r_[m.center[i], X[:, i, :].ravel()]

    def y(i):
        return np.r_[m.positive_anchor[i], Y[:, i, :].ravel()]

    q, j, p, due, stock = y(0), y(1), y(4), x(19), y(17)
    prior = m.p.inventory_survival*x(18)
    material = m.p.m_bar*x(1)
    material[0] += m.p.m_bar
    cap = x(6)+m.p.ramp_weights[0]*x(9)+m.p.ramp_weights[1]*x(10)
    delivery = q+prior-stock
    base = p-material/2
    term = m.xi*m.tau**2*(due-m.c0.commitment/m.c0.q*q)
    lo, hi = boundary(base, term)
    margins = dict(output=q, spot=p, material=material, due=due, new_order=y(2), investment=j,
                   stock=stock, spare=cap-q, flexible=delivery-due, early=m.share*delivery-prior,
                   own_at_one=q-due, delivery_at_one=(1-m.share)*delivery-due,
                   fee_base=base, fee_at_one=base+term, fee=base+term/m.tau)
    floors = {k: lower(v) for k, v in margins.items()}
    return dict(minimum=floors, fee_bracket=[lo, hi],
                fee_signs=[lower(base*t+term) for t in (lo, hi)]), margins


def window_vector(m, h):
    """Two log SDs and five autocorrelation/cross-correlation entries per window."""
    ir, _ = grid.og.loadings(m, h)
    v = []
    for lo, hi in grid.PLAN["windows"]:
        window, _ = grid.moment(ir, lo, hi, np.ones(2))
        v.extend(np.r_[np.log(window["sd"]), window["shape"][2:]])
    return np.asarray(v), ir


def sample(case):
    m, h, _ = grid.b.solve(case)
    v, ir = window_vector(m, h)
    envelope, margins = physical(m, h)
    states = np.tile(m.moving_center(h["coefficients"]), (16, 1))
    states[:, :4] += m.eps*np.asarray(m.p.shock_scales)
    z = m.controls(h["coefficients"], states)
    raw = list(grid.au.audit(m, states, lambda x: m.controls(h["coefficients"], x), z))
    metrics = dict(raw_peak=max(t["peak"] for t in raw),
                   failed=sum(t["peak"] > grid.PLAN["raw"] or t["floor"] <= 0 for t in raw),
                   impact_margin=min(t["floor"] for t in raw), **envelope)
    s = h["solution"]
    reduced = dict(impulses=ir, policy=s["policy"], transition=s["transition"],
                   positions=s["holdings"], moments=v,
                   residuals=np.array([list(t["raw"].values()) for t in raw]))
    # Directly compare equilibrium transfers with their reduced single-parameter form.
    mismatch = z["due"]-m.c0.commitment/m.c0.q*z["q"]
    a = key(case)[2]*m.pref/m.qref
    bills = (z["fee"]+.5*z["m"])*z["toll"]+z["spot"]*(z["delivered"]-z["toll"])
    metrics["accounting"] = max(maximum(bills-z["spot"]*z["delivered"]-a*mismatch*z["due"]),
                                maximum(z["mix_cost"]-.5*a*mismatch**2),
                                maximum(m.theta*z["charge"]-a*m.c0.commitment/m.c0.q*mismatch))
    return metrics, reduced, margins, z


def compare(name, left, right, history):
    a, u, margins, z = sample(left)
    b, w, _, f = sample(right)
    for k, value in margins.items():
        # Coefficients are ordered from current back to the oldest innovation.
        signs = np.where(value[1:] > 0, -1, 1)
        close(lower(value), value[0]+value[1:]@signs, 1e-12)
        history.append(dict(pair=name, margin=k, level=value[0], total_loading=abs(value[1:]).sum(),
                            floor=lower(value), lag_order="".join("+" if q == 1 else "-" for q in signs)))
    return dict(pair=name, left=left, right=right, first=a, second=b,
                differences={k: maximum(u[k]-w[k]) for k in u},
                toll_difference=maximum(z["toll"]-f["toll"]), fee_difference=maximum(z["fee"]-f["fee"]))


def jacobian(case, step, history):
    columns = []
    for k in ("processing", "routing"):
        def vector(d):
            at = dict(case, **{k:case[k]*np.exp(d)})
            m, h, _ = grid.b.solve(at)
            v, _ = window_vector(m, h)
            margins, _ = physical(m, h)
            history.append(dict(**at, target=k, log_step=d, floor=min(margins["minimum"].values()),
                                **{f"moment{i}": x for i, x in enumerate(v)}))
            return v
        columns.append((vector(step)-vector(-step))/(2*step))
    return np.column_stack(columns)


def rank_test(n, design, history):
    raw = [jacobian(design, s, history) for s in PLAN["steps"]]
    coarse, fine = [(4*b-a)/3 for a, b in zip(raw, raw[1:])]
    enriched = np.vstack([fine, [1., 0.]])
    return dict(example=n, jacobian=fine.tolist(), change=maximum(fine-coarse),
                first_order_error=maximum(fine[:, 0]-2*fine[:, 1]),
                market=np.linalg.svd(fine, compute_uv=False).tolist(),
                with_receipts=np.linalg.svd(enriched, compute_uv=False).tolist())


def validate(rec):
    check_hashes(rec, FILES)
    src = grid.validate(read(grid.OUT))
    require(not src["failures"] and rec["plan"] == PLAN and rec["duplicates"] == pairs(src),
            "Changed inputs")
    require(len(rec["duplicates"]) == 18 and len(rec["pairs"]) == 6+len(PLAN["extra"])
            and max(v["gap"] for v in rec["duplicates"]) <= PLAN["pair_tol"], "Class partition")
    for row, (name, c, d) in zip(rec["pairs"], designs(src), strict=True):
        require((row["pair"], row["left"], row["right"]) == (name, c, d)
                and key(c)[:2] == key(d)[:2] and c["processing"] != d["processing"], "Model pair")
        close(key(c)[2], key(d)[2], 1e-12)
        diff = row["differences"]
        require(set(diff) == {"impulses", "policy", "transition", "positions", "moments", "residuals"}
                and all(0 <= t <= PLAN["pair_tol"] for t in diff.values())
                and min(row["toll_difference"], row["fee_difference"]) > PLAN["pair_tol"],
                "Incomplete comparison")
        for v in [row["first"], row["second"]]:
            require(0 <= v["failed"] <= 16 and v["impact_margin"] > 0
                    and ((v["raw_peak"] > grid.PLAN["raw"]) == (v["failed"] > 0))
                    and 0 <= v["accounting"] <= PLAN["identity_tol"], "Accounting and raw audit")
            require(set(v["minimum"]) == set(FLOORS) and min(v["minimum"].values()) > 0,
                    "Linear margin")
            lo, hi = v["fee_bracket"]
            require(0 <= lo < hi < min(c["processing"], d["processing"])
                    and hi-lo <= PLAN["width"] and v["fee_signs"][0] <= 0 < v["fee_signs"][1],
                    "Fee threshold")
        close(row["first"]["fee_bracket"][0], row["second"]["fee_bracket"][0], PLAN["pair_tol"])
    require(rec["derivative_min"] > 0 and [v["example"] for v in rec["rank"]] == PLAN["derivative_points"],
            "Derivative coverage")
    for v in rec["rank"]:
        a = np.asarray(v["jacobian"])
        require(a.shape == (14, 2) and np.isfinite(a).all()
                and 0 <= v["change"] < PLAN["finite_difference_tol"], "Jacobian precision")
        close(v["first_order_error"], maximum(a[:, 0]-2*a[:, 1]), 1e-13)
        for k, matrix, rank in [("market", a, 1), ("with_receipts", np.vstack([a, [1., 0.]]), 2)]:
            sig = np.linalg.svd(matrix, compute_uv=False)
            require(maximum(sig-v[k]) < 1e-11 and sum(sig > sig[0]*PLAN["relative_rank"]) == rank,
                    "Numerical rank")
    return rec


def run(out):
    target = private_directory(out)
    src = grid.validate(read(grid.OUT))
    require(len(src["cases"]) == 42 and not src["failures"], "Incomplete grid")
    history, derivatives, records, ranks = [], [], [], []
    for name, left, right in designs(src):
        item = compare(name, left, right, history)
        records.append(item)
        print(name, item["differences"], flush=True)
    for n in PLAN["derivative_points"]:
        design = next(a for k, a, _ in designs(src) if k == "extra"+str(n))
        info = rank_test(n, design, derivatives)
        ranks.append(info)
        print(n, info["change"], info["market"], info["with_receipts"], flush=True)
    result = dict(sha256_lf=fingerprints(FILES), plan=PLAN, duplicates=pairs(src), pairs=records,
                  rank=ranks, derivative_min=min(item["floor"] for item in derivatives))
    finish(target, result, {"margins.csv": history, "derivatives.csv": derivatives})
    return validate(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    opt = cli.parse_args()
    require(opt.out or not opt.publish, "Run the replay first")
    result = run(opt.out) if opt.out else validate(read(OUT))
    if opt.publish:
        write_json(OUT, result)
    print(len(result["pairs"]), len(result["rank"]), result["derivative_min"])
