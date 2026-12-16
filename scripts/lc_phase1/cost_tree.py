"""Exact short-horizon cost responses on the verified default policy, with E06/E09/E25/E27 accounts."""

import argparse
import csv
import json
from math import fsum
from pathlib import Path

import numpy as np
from check_settled import (
    TOL,
    fingerprint,
    load_frozen,
    require,
    unpack,
    verify_reference,
)
from verify_settled import DOC, digest, guard

from model.dsge.economy import real_costs
from model.dsge.residuals import evaluate
from model.dsge.shocks import kernel, mappings
from model.dsge.state import Branch, effective_capacity, next_state

SPEC = Path(__file__).with_name("cost_tree_design.json")
DESIGN = json.loads(SPEC.read_text(encoding="utf8"))
H = DESIGN["horizon"]
PRICE = ("wage_unit", "m", "load_marginal", "adjust_now", "adjust_next", "capacity_net")
PERCENT = ("m", "P", "F", "Q", "J", "K_e", "C")
SCALE = DESIGN["scale"]


def delta_pair(table, fields):
    signs = [r["sign"] for r in table]
    require(signs.count(1) == signs.count(-1) == len(table) // 2, "balance")
    rows = []
    for key in fields:
        means = [
            fsum(float(r[key]) for r in table if r["sign"] == sign) * 2 / len(table) for sign in (1, -1)
        ]
        plus, minus = means
        base = (plus + minus) / 2
        gap = plus - base
        require(abs(fsum(float(r[key]) for r in table) / len(table) - base) < 2e-13, "unconditional mean")
        ratio = None
        if key in PERCENT:
            require(base > 0.0, "invalid level denominator")
            ratio = 100 * gap / base
        rows.append(
            {
                "h": table[0]["h"],
                "variable": key,
                "plus": plus,
                "minus": minus,
                "base": base,
                "response": gap,
                "percent_of_unconditional": ratio,
            }
        )
    return rows


def start(m):
    group = []
    require(m.p.shock_names[1] == DESIGN["shock"], "cost sign")
    for sign in m.eps[1::2]:
        x = m.base.copy()
        x[:4] = sign * np.array(m.p.shock_scales)
        group.append((int(sign[1]), m.unpack_state(x), [sign.tolist()]))
    return group


def observe(m, s, step, position):
    p = m.p
    kt = effective_capacity(s, p)
    current = m.controls(None, m.pack_state(s)[None, :])
    c = unpack(m, current, 0)
    future_states = [next_state(s, c, e, p) for e in m.eps]
    future = m.controls(None, np.stack([m.pack_state(y) for y in future_states]))
    branches = [
        Branch(prob, e, y, unpack(m, future, j))
        for j, ((prob, e), y) in enumerate(zip(kernel(p), future_states, strict=True))
    ]
    result = evaluate(s, c, branches, p, TOL)
    err = max(float(current["settlement_error"][0]), float(np.max(future["settlement_error"])))
    # h=0 covers all sign triples. The same precommitted stride is used at every later level.
    direct = step == 0 or position % 257 == 0
    diff = verify_reference(m, s, result) if direct else 0.0
    check = bool(result["passed"]) and err <= DESIGN["settlement_limit"]
    if result["domain_errors"]:
        return None, future_states, result, False
    diag = result["diagnostics"]
    require(
        len(branches) == result["branch_count"] == 16 and len(result["residuals"]) == 431, "incomplete audit"
    )
    # Conditional projections share all non-collateral primitives. Their full
    # controls must coincide exactly up to roundoff even when z_kappa differs.
    gap = max(float(np.max(abs(v[::2] - v[1::2]))) for key, v in future.items() if key != "collateral")
    high = future["collateral"][1::2]
    require(np.all(high > future["collateral"][::2]) and gap < DESIGN["numerical_consistency"], "pairing")
    wealth = future["next_bonds"][:, 3] * future["bond_price"]
    slack = wealth - future["collateral"] * future["spot"] * abs(future["h"][:, 2])
    require(np.all(slack[1::2] <= slack[::2] + 1.0e-15), "collateral order")
    extreme = SCALE * sum(p.shock_persistence[3] ** j for j in range(step + 1))
    require(abs(s.z[3] - extreme) < 1.0e-14, "worst collateral path")
    margins = {
        "inventory_gap": diag["inventory_gap"],
        "collateral": diag["collateral_slack"],
        "next_collateral": min(slack),
        "capacity": kt - c.q,
        "investment": c.investment,
        "debt": min(c.next_bonds[:3] - np.array(p.debt_floors)),
        "consumption": min(c.consumption),
        "financial_wealth": diag["financial_net_worth"],
        "future_wealth": diag["min_successor_F_net_worth"],
    }
    check = check and min(margins.values()) > 0.0
    q = c.q
    ke = kt
    load = q / ke
    a = mappings(s, p)
    sdf = p.beta * (future["consumption"][:, 1] / c.consumption[1]) ** (-p.gamma[1])
    # Current marginal adjustment and the future Euler term have different signs.
    adjust_now = p.adjustment_q * (q - s.q_prev)
    adjust_next = -float(m.prob @ (sdf * p.adjustment_q * (future["q"] - q)))
    out = {
        "z_m": s.z[1],
        "m": a["m"],
        "P": c.spot,
        "F": c.forward,
        "Q": q,
        "I": c.inventory,
        "C": c.commitment,
        "J": c.investment,
        "K_e": ke,
        "use_rate": load,
        "flexible": c.flexible,
        "committed": s.commitment_prev,
        "premium": diag["risk_premium"],
        "expected_spot": diag["mean_future_spot"],
        "basis": c.forward - c.spot,
        "variance": diag["variance_future_spot"],
        "H_I": c.positions[0],
        "H_D": c.positions[1],
        "H_F": c.positions[2],
        "wage_unit": c.wage / p.al,
        "load_marginal": p.alpha_q * load**p.nu_q,
        "adjust_now": adjust_now,
        "adjust_next": adjust_next,
        "capacity_net": c.capacity_multiplier - c.lower_q_multiplier,
        "production_resources": real_costs(s, c, p)["production"],
        "input_total": a["m"] * q,
        "load_total": q * p.alpha_q / (p.nu_q + 1) * load**p.nu_q,
        "adjustment_total": p.adjustment_q / 2 * (q - s.q_prev) ** 2,
        "from_covariance": diag["premium_from_covariance_and_collateral"],
    }
    checks = {
        "E09": c.spot - fsum(out[k] for k in PRICE),
        "E25": q - c.flexible - s.commitment_prev,
        "E06": out["production_resources"]
        - fsum(out[k] for k in ("input_total", "load_total", "adjustment_total")),
        "E27": out["premium"] - out["from_covariance"],
        "settlement": err,
        "paired_control_gap": gap,
        "scalar_audit_gap": diff,
    }
    require(abs(checks["E09"] - result["residuals"]["E09.production_foc"]) < 2e-14, "E09 implementation")
    require(abs(checks["E06"]) < 2e-14 and abs(checks["E25"]) < 2e-14, "resource identity")
    require(abs(out["expected_spot"] - float(m.prob @ future["spot"])) < 1.0e-14, "conditional expectation")
    record = {"values": out, "limits": margins, "errors": checks, "scalar": direct}
    return record, future_states, result, check


def contrast(rows, m):
    i = {(s["h"], s["variable"]): s for s in rows}

    def r(h, k):
        return i[h, k]["response"]

    beyond = []
    for h in H:
        d = r(h, "P") - fsum(r(h, k) for k in PRICE)
        z_theory = m.p.shock_scales[1] * m.p.shock_persistence[1] ** h
        # The shock at date zero enters every log-cost history additively.
        analytic = (
            m.p.m_bar
            * np.sinh(z_theory)
            * np.prod([np.cosh(m.p.shock_scales[1] * m.p.shock_persistence[1] ** j) for j in range(h)])
        )
        mean_gap = 0.0
        if h < H[-1]:
            for mode in ("plus", "minus", "base"):
                mean_gap = max(mean_gap, abs(i[h, "expected_spot"][mode] - i[h + 1, "P"][mode]))
        diff = {
            "h": h,
            "m_error": r(h, "m") - analytic,
            "z_error": r(h, "z_m") - z_theory,
            "e09_gap": d,
            "expected_next_gap": mean_gap,
            "output_split": r(h, "Q") - r(h, "flexible") - r(h, "committed"),
            "previous_order": r(h, "committed") - (r(h - 1, "C") if h else 0.0),
            "delivery_gap": r(h, "K_e")
            - (m.p.ramp_weights[0] * r(0, "J") if h == m.p.construction_lag else 0.0),
            "futures_gap": r(h, "F") - (r(h, "expected_spot") - r(h, "premium")),
            "premium_covariance_gap": r(h, "premium") - r(h, "from_covariance"),
        }
        for k, v in diff.items():
            if k != "h":
                require(
                    abs(v)
                    < (TOL if k in ("e09_gap", "premium_covariance_gap") else DESIGN["step_matching"]),
                    (k, h, v),
                )
        beyond.append(diff)
    return beyond


def csvwrite(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def simulate(src, folder):
    doc = json.loads(DOC.read_text(encoding="utf8"))
    guard(doc)
    m, b = load_frozen(src)
    require(
        doc["validation"]["sampled_gate"] and doc["build"]["policy_sha256"] == b["policy_sha256"],
        "use certified policy",
    )
    require(m.risk_scale == SCALE and TOL == DESIGN["precision"] and m.p.construction_lag == H[-1], "design")
    require(
        m.p.shock_persistence[3] >= 0.0
        and np.all(m.eps[::2, :3] == m.eps[1::2, :3])
        and np.all(m.eps[1::2, 3] == 1.0)
        and np.all(m.eps[::2, 3] == -1.0),
        "collateral sign pairing",
    )
    folder.mkdir(exist_ok=False, parents=True)
    levels = start(m)
    failures = []
    means = []
    stats = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for h in H:
            require(len(levels) == 8 ** (h + 1), "missing parents")
            worst = 0.0
            minima = {}
            errors = {}
            count = 0
            points = []
            next_level = []
            fields = None
            for i, (sign, s, path) in enumerate(levels):
                values, children, ev, ok = observe(m, s, h, i)
                if not ok:
                    failures.append(
                        {
                            "h": h,
                            "position": i,
                            "initial_sign": sign,
                            "history": path,
                            "state": s.as_dict(),
                            "audit": ev,
                            "values": values,
                        }
                    )
                if values is None:
                    continue
                worst = max(worst, ev["max_abs_residual"])
                for key, value in values["limits"].items():
                    minima[key] = min(minima.get(key, float("inf")), float(value))
                for key, value in values["errors"].items():
                    errors[key] = max(errors.get(key, 0.0), abs(float(value)))
                count += int(values["scalar"])
                fields = list(values["values"])
                points.append(
                    dict(
                        h=h,
                        sign=sign,
                        index=i,
                        history="signs_" + "".join("+" if e > 0 else "-" for eps in path for e in eps),
                        **values["values"],
                        max_abs=ev["max_abs_residual"],
                        passed=ok,
                    )
                )
                if h < H[-1]:
                    for j in range(1, 16, 2):
                        next_level.append((sign, children[j], path + [m.eps[j].tolist()]))
            stat = {
                "h": h,
                "representatives": len(levels),
                "full_histories": 16 ** (h + 1),
                "evaluations": len(points),
                "scalar_checks": count,
                "raw_peak": worst,
                "failures": sum(r["h"] == h for r in failures),
                "minimum": minima,
                "errors": errors,
            }
            print(h, len(points), stat["failures"], worst, flush=True)
            stats.append(stat)
            if points:
                csvwrite(folder / f"level_{h}.csv", points)
            if len(points) != len(levels):
                break
            means.extend(delta_pair(points, fields))
            levels = next_level
    with (folder / "failures.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for entry in failures:
            out.write(json.dumps(entry, allow_nan=False) + "\n")
    passed = not failures and len(stats) == len(H)
    if passed:
        cross = contrast(means, m)
        csvwrite(folder / "responses.csv", means)
        csvwrite(folder / "identities.csv", cross)
    require(fingerprint(src / "policy.npz") == b["policy_sha256"], "changed while in use")
    record = {
        "policy_sha256": b["policy_sha256"],
        "design_sha256_lf": digest(SPEC),
        "code_sha256_lf": digest(Path(__file__)),
        "input_validation_sha256_lf": digest(DOC),
        "n_failures": len(failures),
        "complete": passed,
        "levels": stats,
        "branches_checked": 16,
        "mc_draws": 0,
        "sign_history_classes": sum(x["representatives"] for x in stats),
        "histories_represented": sum(x["full_histories"] for x in stats),
        "scope": "Conditional means for h=0..3. Synthetic default economy. No empirical or causal attribution.",
        "outputs": {p.name: fingerprint(p) for p in sorted(folder.iterdir())},
    }
    (folder / "tree.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    require(passed, "Failures recorded. No response summary released.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    simulate(a.frozen, a.out)
