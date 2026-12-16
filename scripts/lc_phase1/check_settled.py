"""Reprice all current and future decisions from disk. Keep prior rejections and every new failure."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from check_higher_order import stability, states
from solve_settled import PLAN, ROOT, Settled, fingerprint, identities, require

from model.dsge.parameters import Parameters
from model.dsge.residuals import evaluate
from model.dsge.shocks import kernel
from model.dsge.state import Branch, Choice, State, effective_capacity, next_state

TOL = PLAN["tolerance"]
FRESH = PLAN["additional_panel"]


def load_frozen(folder):
    build = json.loads((folder / "build.json").read_text(encoding="utf8"))
    require(build["sha256_lf"] == identities(), "economic code or solver changed")
    file = folder / "policy.npz"
    require(fingerprint(file) == build["policy_sha256"], "policy digest")
    m = Settled.load(file)
    require(m.p == Parameters() and m.risk_scale == PLAN["scale"], "actual parameter file")
    require(m.branch_count == 16 and np.all(m.prob == 1 / 16), "shock law")
    require(len(m.real) == build["real_order"] == PLAN["min_real_order"], "control order")
    require(len(m.hedges) == len(m.real) + PLAN["degree_h_offset"], "position order")
    return m, build


def from_record(obj):
    return State(**{k: np.asarray(v, dtype=float) if isinstance(v, list) else v for k, v in obj.items()})


def prior(path):
    with path.open(encoding="utf8") as inp:
        for line in inp:
            data = json.loads(line)
            r = data["case"]
            require(not r["passed"] and data["state"]["inventory_prev"] == 0.0, "unusable prior state")
            yield (
                "exact_Q4_" + r["group"],
                r["seed"],
                r["period"],
                r["child"],
                data["history"],
                from_record(data["state"]),
            )


ARCHIVE = ROOT / "docs/validation/lc_phase1_q4_rejected_20261216.csv"
FIELD_NAMES = (
    "z_omega",
    "z_m",
    "z_pj",
    "z_kappa",
    "q_prev",
    "inventory_prev",
    "commitment_prev",
    "mature",
    "build1",
    "build2",
    "ramp1",
    "ramp2",
    "bond_W",
    "bond_I",
    "bond_D",
    "bond_F",
    "old_I",
    "old_D",
    "old_F",
    "old_forward",
)


def project_rejections(source, dest):
    from model.dsge.state import state_vector

    with source.open(encoding="utf8") as inp, dest.open("x", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["row", "group", "seed", "period", "child", "history", "old_worst", "old_peak", *FIELD_NAMES]
        )
        for line in inp:
            item = json.loads(line)
            r = item["case"]
            require(not r["passed"] and r["max_abs"] > TOL, "expected failed case")
            values = state_vector(from_record(item["state"])).tolist()
            writer.writerow(
                [
                    item["row"],
                    r["group"],
                    r["seed"],
                    r["period"],
                    r["child"],
                    "signs_" + item["history"],
                    r["worst"],
                    r["max_abs"],
                    *values,
                ]
            )


def saved_prior(path):
    last = -1
    with path.open(encoding="utf8") as inp:
        for row in csv.DictReader(inp):
            v = np.array([float(row[name]) for name in FIELD_NAMES])
            require(np.isfinite(v).all() and v[5] == 0.0, "invalid archived state")
            require(int(row["row"]) > last and float(row["old_peak"]) > TOL, "order or rejection")
            last = int(row["row"])
            s = State(v[:4], *v[4:8], v[8:10], v[10:12], v[12:16], v[16:19], v[19])
            yield (
                "exact_Q4_" + row["group"],
                int(row["seed"]),
                int(row["period"]),
                int(row["child"]),
                row["history"].removeprefix("signs_"),
                s,
            )


def extra(m):
    d = FRESH
    rng = np.random.default_rng(d["holdout_seed"])
    w = d["half_width"]
    for j, u in enumerate(rng.uniform(-w, w, (d["holdout_n"], m.ns))):
        yield "new_box", d["holdout_seed"], j, -1, "", m.unpack_state(m.base + m.scale * u)
    for seed in [*d["path_seeds"], *d["longer_seeds"]]:
        long = seed in d["longer_seeds"]
        rng = np.random.default_rng(seed)
        x = m.base.copy()
        if not long:
            x[4:] += m.scale[4:] * rng.uniform(-0.5, 0.5, m.ns - 4)
        trail = ""
        c = None
        count = d["longer_months"] if long else d["periods"]
        for j in range(count):
            eps = rng.choice([-1.0, 1.0], size=4)
            trail += "".join("+" if k > 0 else "-" for k in eps)
            if j == 0:
                x[:4] = eps * np.array(m.p.shock_scales)
                s = m.unpack_state(x)
            else:
                s = next_state(s, c, eps, m.p)
            yield "new_long" if long else "new_path", seed, j, -1, trail, s
            c = m.choice(None, s)
            if not long and j in d["checkpoints"]:
                for k, child in enumerate(m.eps):
                    codes = "".join("+" if v > 0 else "-" for v in child)
                    yield "new_child", seed, j, k, trail + codes, next_state(s, c, child, m.p)


def unpack(m, data, i):
    a = {k: v[i] for k, v in data.items()}
    shadow = a["shadow"]
    return Choice(
        a["q"],
        a["j"],
        a["ds"],
        a["c"],
        0.0,
        a["consumption"],
        a["nw"],
        a["nd"],
        a["n0"],
        a["w"],
        a["spot"],
        a["forward"],
        a["p0"],
        a["pb"],
        a["y0"],
        a["yb"],
        a["output"],
        1 / a["bond_price"],
        a["next_bonds"],
        a["h"],
        shadow[0],
        shadow[1 : 1 + m.l],
        shadow[1 + m.l :],
    )


def at_point(m, s):
    require(s.inventory_prev == 0.0, "inventory regime")
    data = m.controls(None, m.pack_state(s)[None, :])
    c = unpack(m, data, 0)
    law = kernel(m.p)
    successors = [next_state(s, c, e, m.p) for p, e in law]
    future = m.controls(None, np.stack([m.pack_state(z) for z in successors]))
    branch = [
        Branch(p, e, z, unpack(m, future, j))
        for j, ((p, e), z) in enumerate(zip(law, successors, strict=True))
    ]
    result = evaluate(s, c, branch, m.p, tolerance=TOL)
    err = max(float(data["settlement_error"][0]), float(max(future["settlement_error"])))
    return c, result, err


def verify_reference(m, s, result):
    raw = m.audit(None, s, TOL)
    require(
        raw["domain_errors"] == result["domain_errors"] and raw["passed"] == result["passed"], "direct audit"
    )
    a, b = raw["residuals"], result["residuals"]
    require(set(a) == set(b), "equation comparison")
    gap = max((abs(a[k] - b[k]) for k in a), default=0.0)
    require(gap < 2.0e-12, "vectorized vs scalar branch")
    return gap


def validate(m, stream, tag, folder):
    records = []
    limits = {}
    maxima = {}
    totals = {}
    first = {}
    failures = 0
    n_direct = 0
    direct = 0.0
    top = 0.0
    err = 0.0
    worst = None
    with (folder / (tag + "_failures.jsonl")).open("x", encoding="utf8", newline="\n") as file:
        for idx, (group, seed, j, k, history, s) in enumerate(stream):
            c, ev, balance = at_point(m, s)
            err = max(err, balance)
            d = ev.get("diagnostics", {})
            errors = ev["domain_errors"]
            peak = ev["max_abs_residual"]
            eq = ev["residuals"]
            if not errors:
                require(
                    ev["branch_count"] == 16 and len(eq) == 431 and np.isfinite(peak),
                    "incomplete evaluation",
                )
            if idx % 211 == 0:
                direct = max(direct, verify_reference(m, s, ev))
                n_direct += 1
            if peak is not None and peak > top:
                top = peak
                worst = (s, ev)
            passed = bool(ev["passed"]) and balance <= PLAN["settlement_error_limit"]
            row = {
                "group": group,
                "seed": seed,
                "period": j,
                "child": k,
                "passed": passed,
                "domain": bool(errors),
                "max_abs": peak,
                "largest_condition": max(eq, key=lambda z: abs(eq[z])) if eq else "",
                "wealth_error": balance,
                "Q": c.q,
                "J": c.investment,
                "C": c.commitment,
                "P": c.spot,
                "F": c.forward,
                "K_e": effective_capacity(s, m.p),
                "I": c.inventory,
                "H_I": c.positions[0],
                "H_D": c.positions[1],
                "H_F": c.positions[2],
                "var_P": d.get("variance_future_spot"),
                "premium": d.get("risk_premium"),
            }
            if not passed:
                failures += 1
                fail = {
                    "index": idx,
                    "case": row,
                    "state": s.as_dict(),
                    "choice": c.as_dict(),
                    "sign_history": history,
                    "domain": errors,
                    "residuals": eq,
                }
                file.write(json.dumps(fail, allow_nan=False) + "\n")
                if k == -1 and seed >= 0:
                    first.setdefault(group + "_" + str(seed), j)
            records.append(row)
            for name, w in eq.items():
                maxima[name] = max(abs(w), maxima.get(name, 0.0))
            group_stats = totals.setdefault(group, {"n": 0, "failed": 0, "domain": 0, "peak": 0.0})
            group_stats["n"] += 1
            group_stats["failed"] += int(not passed)
            group_stats["domain"] += int(bool(errors))
            if peak is not None:
                group_stats["peak"] = max(group_stats["peak"], peak)
            quantities = {
                "production": c.q,
                "investment": c.investment,
                "consumption": min(c.consumption),
                "capacity": effective_capacity(s, m.p) - c.q,
                "inventory_gap": d.get("inventory_gap"),
                "debt": min(c.next_bonds[:3] - np.array(m.p.debt_floors)),
                "collateral": d.get("collateral_slack"),
                "financial_wealth": d.get("financial_net_worth"),
                "successor_wealth": d.get("min_successor_F_net_worth"),
                "spot_variance": d.get("variance_future_spot"),
            }
            for name, value in quantities.items():
                if value is not None:
                    limits[name] = min(limits.get(name, float("inf")), float(value))
    if worst:
        direct = max(direct, verify_reference(m, *worst))
        n_direct += 1
    require(top == max(maxima.values()), "peak accounting")
    with (folder / (tag + "_cases.csv")).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    peaks = dict(sorted(maxima.items(), key=lambda entry: -entry[1]))
    (folder / (tag + "_equations.json")).write_text(
        json.dumps(peaks, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    output = {
        "n": len(records),
        "failed": failures,
        "domain": sum(t["domain"] for t in totals.values()),
        "raw_peak": top,
        "maximum_settlement_gap": err,
        "minimum": limits,
        "groups": totals,
        "conditions": len(maxima),
        "largest_conditions": dict(list(peaks.items())[:12]),
        "first_failures": first,
        "direct_reference_comparisons": n_direct,
        "maximum_scalar_difference": direct,
        "all_passed": failures == 0 and min(limits.values()) > 0.0,
    }
    print(tag, len(records), failures, top, err, flush=True)
    return output


def run(src, previous, out):
    m, b = load_frozen(src)
    rho = stability(m)
    q4 = json.loads((ROOT / "docs/validation/lc_phase1_expansion_20261216.json").read_text(encoding="utf8"))
    record = q4["checks"][str(m.risk_scale)]
    require(record["failed"] == PLAN["prior_failures"], "old rejection count")
    old_hash = record["output_sha256"]["failures.jsonl"]
    compressed_hash = hashlib.sha256(ARCHIVE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(
        compressed_hash == "179491055ca274d04e9995e399da95909c246442990eb4b699cbb017fcb74040",
        "Q4 states changed",
    )
    if previous is not None:
        require(fingerprint(previous) == old_hash, "prior file differs")
        from model.dsge.state import state_vector

        for original, portable in zip(prior(previous), saved_prior(ARCHIVE), strict=True):
            require(
                original[:-1] == portable[:-1]
                and np.array_equal(state_vector(original[-1]), state_vector(portable[-1])),
                "prior state differs",
            )
    out.mkdir(exist_ok=False, parents=True)
    reports = {}
    for key, stream, n in [
        ("campaign", states(m), 2839),
        ("rejected", saved_prior(ARCHIVE), 2823),
        ("new", extra(m), 1400),
    ]:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            reports[key] = validate(m, stream, key, out)
        require(reports[key]["n"] == n, (key, "sample count"))
    require(reports["new"]["groups"]["new_child"]["n"] == 512, "additional successors")
    require(fingerprint(src / "policy.npz") == b["policy_sha256"], "policy modified")
    gate = bool(rho <= PLAN["spectral_limit"] and all(r["all_passed"] for r in reports.values()))
    report = {
        "policy_sha256": b["policy_sha256"],
        "prior_failures_sha256": old_hash,
        "prior_states_sha256_lf": compressed_hash,
        "original_states_reconciled": previous is not None,
        "evaluated_states": sum(r["n"] for r in reports.values()),
        "distinct_samples": False,
        "largest_raw_residual": max(r["raw_peak"] for r in reports.values()),
        "failures": sum(r["failed"] for r in reports.values()),
        "threshold": TOL,
        "spectral_radius": rho,
        "branches": m.branch_count,
        "sampled_gate": gate,
        "scope": "Finite overlapping probes at synthetic defaults only. No global or empirical claim.",
        "price_and_wealth_rule": "Two fixed settlement iterations. Same rule at every current and successor state.",
        "validation_sha256_lf": hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "output_sha256": {f.name: fingerprint(f) for f in sorted(out.iterdir())},
        "reports": reports,
        "history_fitted": False,
        "stationary_distribution_proved": False,
        "global_or_invariant_domain_proved": False,
        "previous_rejections_retained": True,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    print("sampled_gate", gate, "radius", rho, "total failures", report["failures"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--previous", type=Path, help="Optional exact Q4 failures.jsonl reconciliation")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.frozen, args.previous, args.out)
