"""Reconcile finite R7C responses with two spot identities, orders, starts and basis."""

import argparse
from math import fsum, isfinite, log1p
from pathlib import Path
from statistics import fmean

import numpy as np

from . import branch
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    rows,
    write_json,
)

SPEC = HERE / "account_scope.json"
PLAN = read(SPEC)
FILES = [*branch.FILES, SPEC, Path(__file__).resolve(), HERE / "branch.py", audit("branch"), branch.SAVED]
SAVED = audit("account").with_suffix(".csv")
RULES = {
    "supply": ("P", ["m", "wage_unit", "load_Q", "load_K", "adjust_now", "adjust_next", "capacity_net"]),
    "demand": ("P", ["taste", "composite_output", "relative_price", "flex_use"]),
    "orders": ("C", ["next_use", "joint_weight", "future_adjust", "current_adjust"]),
    "starts": ("J", ["shadow", "discount", "co_movement", "resource", "queue"]),
    "basis": ("basis", ["expected_spot", "minus_spot", "minus_premium"]),
}


def log_gap(x, y):
    require(isfinite(x) and isfinite(y) and min(x, y) > 0, "Positive log arguments")
    return log1p((x - y) / y)


def logarithmic(x, y):
    g = log_gap(x, y)
    return (x - y) / g if g else x


def paired(p, a, b):
    """Identical other signs. Allocate pairwise before integration, in levels."""
    out = {k: (a[k] - b[k]) / 2 for k in a}
    lp = logarithmic(a["P"], b["P"]) / 2
    lc = logarithmic(a["load_marginal"], b["load_marginal"]) * p.nu_q / 2

    def logd(k):
        return log_gap(a[k], b[k])

    out.update(
        taste=lp * logd("omega"),
        composite_output=lp * logd("Y"),
        relative_price=lp * (1 - p.epsilon) * logd("pb"),
        flex_use=-lp * logd("flexible"),
        load_Q=lc * logd("Q"),
        load_K=-lc * logd("K_e"),
        minus_spot=-out["P"],
        minus_premium=-out["premium"],
        shadow=out["next_shadow"] * (a["price_income"] + b["price_income"]) / (2 * p.chi_j),
        discount=out["price_income"] * (a["next_shadow"] + b["next_shadow"]) / (2 * p.chi_j),
    )
    close(out["load_Q"] + out["load_K"], out["load_marginal"], 1e-13)
    close(out["shadow"] + out["discount"], out["value_product"], 1e-13)
    return out


def orders(theta, k, c, old, md, prices, physical, next_c, weights):
    # Z is evaluated from the same successors used in the original equations.
    def mean(v):
        return float(weights @ v)

    w = md * prices
    Z = mean(w)
    need = mean(physical)
    require(Z > 0 and c > 0 and 0 < theta < 1 and np.min(md) > 0, "Interior procurement")
    factor = (1 - theta) * k * c / Z
    return {
        "expected_use": need,
        "Z": Z,
        "next_use": theta * need,
        "joint_weight": theta * mean((w - Z) * (physical - need)) / Z,
        "future_adjust": factor * mean(md * (next_c - c)),
        "current_adjust": -factor * (c - old),
    }


def detail(m, state, future_states, original):
    x = m.pack_state(state)[None, :]
    p = m.p
    wt = m.prob
    cur = m.controls(None, x)
    fut = m.controls(None, np.stack([m.pack_state(v) for v in future_states]))
    require(len(wt) == 16 and np.all(wt == 1 / 16) and m.l == 2 and p.construction_lag == 3, "Timing")
    require(np.max(abs(fut["settlement_error"])) <= PLAN["settlement"], "Next settlement")
    u = {k: float(v) for k, v in original.items()}
    for x1, x2 in (("P", "spot"), ("F", "forward"), ("Q", "q"), ("J", "j"), ("C", "c")):
        close(u[x1], float(cur[x2][0]), 1e-13)
    require(u["I"] == 0 and u["J"] > 0, "Different branch")
    mds = p.beta * (fut["consumption"] / cur["consumption"][0]) ** (-np.asarray(p.gamma))
    md = mds[:, 2]
    mi = mds[:, 1]
    demand = fut["ds"] + u["C"]
    require(np.max(abs(demand - fut["q"])) < 1e-13, "Use and production")
    price = fut["spot"]
    close(float(wt @ price), u["expected_spot"], 1e-13)
    theta = p.alpha_c / (p.alpha_c + p.alpha_s)
    u.update(orders(theta, p.adjustment_c, u["C"], state.commitment_prev, md, price, demand, fut["c"], wt))
    u.update(Y=float(cur["output"][0]), pb=float(cur["pb"][0]), omega=float(cur["omega"][0]))
    prod = fut["shadow"][:, m.l]
    price_income = float(wt @ mi)
    next_shadow = float(wt @ prod)
    u.update(
        price_income=price_income,
        next_shadow=next_shadow,
        value_product=price_income * next_shadow / p.chi_j,
        co_movement=float(wt @ ((mi - price_income) * (prod - next_shadow))) / p.chi_j,
        resource=-float(cur["pj"][0]) / p.chi_j,
        queue=-p.congestion * float(x[0, 7 : 7 + m.l].sum()) / p.chi_j,
    )
    err = {
        "P_04_37": u["P"] - p.alpha_s * u["omega"] * u["Y"] * u["pb"] ** (1 - p.epsilon) / u["flexible"],
        "E22_D": u["Z"] - u["F"] * float(wt @ md),
        "C_04_05_23": u["C"] - fsum(u[k] for k in RULES["orders"][1]),
        "J_16": u["J"] - fsum(u[k] for k in ["value_product", "co_movement", "resource", "queue"]),
        "P_09": u["P"] - fsum(u[k] for k in branch.tree.PRICE),
        "basis": u["basis"] - (u["expected_spot"] - u["premium"] - u["P"]),
    }
    return u, err


def match(nodes, idx):
    pairs = []
    for path, v in nodes.items():
        if path[idx] < 0:
            continue
        alt = path[:idx] + (-1,) + path[idx + 1 :]
        require(alt in nodes and path[idx] == 1, "Missing arm")
        pairs.append((path, v, nodes[alt]))
    require(2 * len(pairs) == len(nodes) > 0, "Unbalanced tree")
    return pairs


def response_summary(p, nodes, target, h, ref):
    paired_states = match(nodes, branch.TARGETS[target])
    results = []
    pairs = []
    for k, a, b in paired_states:
        y = paired(p, a, b)
        errors = {name: y[metric] - fsum(y[c] for c in terms) for name, (metric, terms) in RULES.items()}
        pairs.append(
            {
                "target": target,
                "h": h,
                "positive_history": "s" + "".join("+" if x > 0 else "-" for x in k),
                **errors,
            }
        )
        results.append(y)

    def avg(key):
        return fmean(v[key] for v in results)

    summary = []
    for name, (metric, terms) in RULES.items():
        truth = ref[target, h, metric]
        delta = truth["response"]
        close(avg(metric), delta, 1.0e-13)
        pieces = [avg(k) for k in terms]
        err = delta - fsum(pieces)
        maxpair = max(abs(p[name]) for p in pairs)
        base = truth["base"] if name != "basis" else None
        if name == "orders":
            base = avg("expected_use")
            if h < 3:
                close(base, ref[target, h + 1, "Q"]["response"], PLAN["expectation_check"])
            if abs(base) <= PLAN["minimum_use_response"]:
                base = None
        summary.extend(
            {
                "target": target,
                "h": h,
                "identity": name,
                "variable": metric,
                "term": field,
                "level_change": val,
                "change_total": delta,
                "normalizer": base,
                "normalized_pct": 100 * val / base if base else None,
                "total_pct": 100 * delta / base if base else None,
                "adding_error": err,
                "max_pair_error": maxpair,
                "pairs": len(results),
            }
            for field, val in zip(terms, pieces, strict=True)
        )
    return summary, pairs


def references():
    table = rows(branch.SAVED)
    out = {
        (x["target"], int(x["h"]), x["variable"]): {k: float(x[k]) for k in ("response", "base")}
        for x in table
    }
    require(len(out) == len(table) == 248, "Target reference")
    return out


def compute(source, policy, out):
    target = private_directory(out)
    original = branch.verify()
    m, meta = branch.collocate.load(source, policy)
    require(
        digest(policy / "policy.json") == original["frozen"]
        and branch.projection.verify()["policy"] == meta,
        "Only frozen R7C",
    )
    require(
        PLAN["residual"] == branch.tree.TOL
        and PLAN["settlement"] == branch.tree.DESIGN["settlement_limit"],
        "Tolerance",
    )
    ref = references()
    work = [(s, tuple(map(int, path[0]))) for _, s, path in branch.tree.start(m)]
    table = []
    details = []
    records = []
    bad = []
    for h in branch.tree.H:
        descendants = []
        layer = {}
        for i, (s, path) in enumerate(work):
            v, children, ev, ok = branch.tree.observe(m, s, h, i)
            if not ok or v is None:
                bad.append(
                    {
                        "h": h,
                        "path": path,
                        "state": s.as_dict(),
                        "domain": ev["domain_errors"],
                        "residuals": {k: float(x) for k, x in ev["residuals"].items()},
                    }
                )
                write_json(target / "failure.json", bad)
                raise ValueError("Failed original equilibrium check. No decomposition.")
            require(
                path not in layer and ev["branch_count"] == 16 and len(ev["residuals"]) == 431,
                "Original tree",
            )
            u, err = detail(m, s, children, v["values"])
            layer[path] = u
            records.append({"h": h, "index": i, "original_max": float(ev["max_abs_residual"]), **err})
            if h < 3:
                descendants.extend((children[j], path + tuple(map(int, m.eps[j]))) for j in range(1, 16, 2))
        require(len(layer) == original["checks"][h]["audited_parents"] == 8 ** (h + 1), "Pair count")
        for shock in branch.TARGETS:
            panel, checks = response_summary(m.p, layer, shock, h, ref)
            table.extend(panel)
            details.extend(checks)
        work = descendants
        print(h, len(layer), flush=True)
    worst = {k: max(abs(row[k]) for row in records) for k in records[0] if k not in ("h", "index")}
    totals = {k: max(row["max_pair_error"] for row in table if row["identity"] == k) for k in RULES}
    require(max(max(worst.values()), max(totals.values())) <= PLAN["residual"], "Insufficient accuracy")
    info = {
        "sha256_lf": fingerprints(FILES),
        "plan": PLAN,
        "policy": original["frozen"],
        "theta": m.p.alpha_c / (m.p.alpha_c + m.p.alpha_s),
        "levels": len(records),
        "branches": 16 * len(records),
        "paired": len(details),
        "terms": len(table),
        "maxima": worst,
        "paired_maxima": totals,
        "means_max": max(abs(r["adding_error"]) for r in table),
        "evidence": "Arithmetic decompositions in the same equilibrium under synthetic parameters. No independent channel attribution or historical estimation.",
        "shock_history_fit": False,
        "policy_adjusted": False,
    }
    return finish(
        target, info, {"方程响应分项.csv": table, "节点恒等核对.csv": records, "配对差额.csv": details}
    )


def verify():
    r = read(audit("account"))
    check_hashes(r, FILES)
    require(r["policy"] == read(audit("branch"))["frozen"] and r["plan"] == PLAN, "Record")
    require(r["levels"] == 4680 and r["branches"] == 74880 and r["paired"] == 4680, "Locations")
    require(
        max(*r["maxima"].values(), *r["paired_maxima"].values(), r["means_max"]) <= PLAN["residual"],
        "Residual",
    )
    require(r["local_sha256"]["方程响应分项.csv"] == digest(SAVED, True), "Summary fingerprint")
    d = rows(SAVED)
    require(len(d) == r["terms"] == 8 * sum(len(q[1]) for q in RULES.values()), "All terms")
    ref = references()
    for t in branch.TARGETS:
        for h in range(4):
            for n, (v, keys) in RULES.items():
                s = [x for x in d if x["target"] == t and x["identity"] == n and int(x["h"]) == h]
                require(
                    [x["term"] for x in s] == keys and all(int(x["pairs"]) == 8 ** (h + 1) // 2 for x in s),
                    "Term",
                )
                close(fsum(float(x["level_change"]) for x in s), ref[t, h, v]["response"], PLAN["residual"])
                if n == "orders":
                    close(float(s[0]["normalized_pct"]), 100 * r["theta"], 1e-10)
                    if h < 3:
                        close(
                            float(s[0]["normalizer"]),
                            ref[t, h + 1, "Q"]["response"],
                            PLAN["expectation_check"],
                        )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for a in ("frozen", "policy", "out"):
        cli.add_argument("--" + a, type=Path)
    opt = cli.parse_args()
    paths = [opt.frozen, opt.policy, opt.out]
    require(all(paths) or not any(paths), "Provide all paths")
    z = compute(*paths) if opt.out else verify()
    print(z["maxima"], z["paired_maxima"])
