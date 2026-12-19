"""One structural parameter at a time, conditional on known initial wealth.

No market values or estimation of a nonlinear likelihood. Reuse finite_score for
every generator, including paired archived R7C histories.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.linear_re import linear_irfs, select_portfolio
from model.dsge.local_projection import LocalProjection

from . import domains, finite_kernels as kernels, finite_score as fs, recover_pair, recovery
from .record import HERE, audit, digest, fingerprints, finish, private_directory, read, require, rows

SPEC = HERE / "solo_scope.json"
PLAN = read(SPEC)
FILES = list(dict.fromkeys([*recover_pair.FILES, audit("recover_pair"), SPEC, Path(__file__).resolve()]))
NO_FEEDBACK = (fs.LINK[0], 0.0, fs.LINK[2])


def point(target, x):
    require(target in ("rho", "sigma"), "Unknown target")
    r, s = fs.BASE[:2]
    return (x if target == "rho" else r, x if target == "sigma" else s, 0.0, 0.0)


def load_inputs(ex):
    parent = domains.verify()
    pair = recover_pair.verify()
    folder = Path(ex) / "11_候选政策独立验证"
    known = parent["parts"]["fresh_iid"]
    require(parent == read(folder / "audit.json") and known["finite_gate"]
            and known["policy"] == pair["policy"] == PLAN["r7c"], "R7C sample")
    bank, meta = kernels.load_bank(Path(ex) / "08_参数恢复/线性载荷")
    require(meta == recovery.verify()["bank"], "Wrong bank")
    history = known["local_sha256"]["history.csv"]
    table = rows(folder / "fresh_iid/history.csv", history)
    ref = fs.observed(fs.raw_load(bank[fs.BASE]))
    lin, nl, _ = recover_pair.matrices(table, "fresh_iid", ref)
    return bank, (lin, nl), dict(history=history, kernels=meta["kernels"],
                                  archived_seeds=domains.PLAN["holdout"])


def family(bank):
    # Only the two off-grid generating points require new impulse responses.
    extra = []
    for k, truths in PLAN["holdouts"].items():
        key = point(k, truths[-1])
        require(truths[-1] not in fs.PLAN[k] and key not in bank, "Off-grid truth")
        bank[key], checks = kernels.solve_one(key)
        extra.append({key: value.item() if isinstance(value, np.generic) else value
                      for key, value in checks.items()})
    return extra


def wealth_response(key, impulse):
    """Observable logs per unit of an inherited W-to-I bond transfer."""
    p = kernels.REFERENCE
    r, s = key[:2]
    ar = list(p.shock_persistence)
    ar[1] = r
    scales = list(p.shock_scales)
    scales[1] = s
    m = LocalProjection(replace(p, shock_persistence=tuple(ar), shock_scales=tuple(scales)))
    selected = select_portfolio(m)
    sol = selected["solution"]
    roots = sol["closed_eigenvalues"]
    lim = kernels.LIMITS
    require((abs(roots - 1) < lim["neutral"]).sum() == 3 and max(abs(roots)) < lim["maximum_root"]
            and sol["linear_equation_max_residual"] < lim["linear"]
            and selected["portfolio_scaled_residual"] < lim["portfolio"], "Wealth slice")
    ir = linear_irfs(m, sol, fs.T - 1)
    for row in ir["rows"]:
        j = p.shock_names.index(row["shock"])
        ref = np.array([row["P_percent"], row["Q_percent"], row["F_percent"] - row["P_percent"]])
        require(np.max(abs(impulse[row["month"], :3, j] - ref / 100)) < 1e-10, "Bank drift")
    delta = np.array([-1.0, 1.0, 0.0])
    for d in PLAN["wealth_shifts"]:
        require(min(m.s0.bonds[:3] + d * delta - p.debt_floors) > 0, "Initial debt")
    state = np.zeros(m.ns)
    state[m.bslice] = delta / m.scale[m.bslice]
    means = np.empty((3, fs.T))
    for t in range(fs.T):
        q, _, _, spot, forward = (ir["observable_derivative"] @ state)[:5]
        means[:, t] = spot / m.c0.spot, q / m.c0.q, forward / m.c0.forward - spot / m.c0.spot
        state = sol["transition"] @ state
    return means


def observed_mean(mean, link):
    p, q, b = mean
    return np.concatenate(
        [fs.DATES[k] @ v for k, v in zip(fs.LABELS, [p, q, b, link[1] * p], strict=True)]
    )


def fit(target, method, bank, wealth, data, shifts, no_feedback=False):
    """Inputs contain paths and known bond transfers only. Fail closed on any bad loss."""
    idx = fs.view(method)
    y = data[idx]
    links = [NO_FEEDBACK] if no_feedback else fs.method_link(method)
    valid = np.ones(y.shape[1], dtype=bool)
    best = np.full(y.shape[1], np.inf)
    estimates = np.full((len(best), 4), np.nan)
    for x in fs.PLAN[target]:
        key = point(target, x)
        raw = fs.raw_load(bank[key])
        for link in links:
            mean = observed_mean(wealth[key], link)[idx]
            loss, _, _ = fs.criterion(fs.observed(raw, link)[idx], y - mean[:, None] * shifts)
            valid &= np.isfinite(loss)
            better = loss < best
            best[better] = loss[better]
            estimates[better] = (x, *link)
    estimates[~valid] = np.nan
    return estimates


def score(target, estimates, truth):
    x = estimates[:, 0]
    good = np.isfinite(x)
    errors = x - truth if target == "rho" else x / truth - 1
    hit = good & (abs(errors) <= PLAN["tolerance"][target] + PLAN["roundoff"])
    grid = fs.PLAN[target]
    lo, hi = x == min(grid), x == max(grid)
    edge = lo | hi
    n, misses = len(x), int((~good).sum())
    valid = errors[good]
    near = float(hit.mean())
    boundary = float(edge.mean())
    metrics = dict(
        n=n, failures=misses, hits=int(hit.sum()), on_lower=int(lo.sum()), on_upper=int(hi.sum()),
        near=near, edge=boundary, mc_se_near=float(hit.std() / np.sqrt(n)),
        mc_se_edge=float(edge.std() / np.sqrt(n)),
        bias=float(valid.mean()) if len(valid) else None,
        rmse=float(np.sqrt(np.mean(valid ** 2))) if len(valid) else None,
        error_unit="absolute scale" if target == "rho" else "fraction of truth",
        passed=misses == 0 and near >= PLAN["min_near"] and boundary <= PLAN["max_edge"],
    )
    return metrics, good, hit, edge


def scenarios(target, bank, paired, draws, means):
    baseline = PLAN["baseline"][target]
    raw = fs.raw_load(bank[fs.BASE])
    base = fs.observed(raw) @ draws
    result = [("baseline", baseline, 0.0, base)]
    for x in PLAN["holdouts"][target]:
        y = fs.observed(fs.raw_load(bank[point(target, x)])) @ draws
        result.append(("holdout", x, 0.0, y))
    for d in PLAN["wealth_shifts"]:
        y = base + d * observed_mean(means[fs.BASE], fs.LINK)[:, None]
        result.append(("wealth", baseline, d, y))
    result.extend([("paired_linear", baseline, 0.0, paired[0]), ("paired_R7C", baseline, 0.0, paired[1])])
    return result


def evaluate(target, method, cases, bank, means, metrics, paths, no_feedback=False):
    y = np.hstack([data for _, _, _, data in cases])
    counts = [data.shape[1] for _, _, _, data in cases]
    shifts = np.repeat([d for _, _, d, _ in cases], counts)
    fits = fit(target, method, bank, means, y, shifts, no_feedback)
    split = np.split(fits, np.cumsum(counts)[:-1])
    for (name, truth, shift, _), est in zip(cases, split, strict=True):
        required = method in PLAN["methods"] and not no_feedback
        key = dict(target=target, method=method, scenario=name, truth=truth, wealth=shift, required=required)
        row, good, hit, edge = score(target, est, truth)
        metrics.append(dict(**key, **row))
        archived = name.startswith("paired_")
        seeds = domains.PLAN["holdout"]["iid"] if archived else PLAN["seeds"]
        count = recover_pair.N if archived else PLAN["replications_per_seed"]
        require(len(est) == count * len(seeds), "Incomplete design")
        for i, (x, lam, g, noise) in enumerate(est):
            link = "M" in method and good[i]
            paths.append(dict(
                **key, seed=seeds[i // count], path=i % count, failed=not good[i],
                estimate=x if good[i] else None, near=bool(hit[i]), edge=bool(edge[i]),
                loading=lam if link else None, feedback=g if link else None, noise=noise if link else None,
            ))


def run(ex):
    hashes = fingerprints(FILES)
    require(fs.T == 35 and {k: len(v) for k, v in fs.DATES.items()} == PLAN["masks"]
            and tuple(PLAN["baseline"][k] for k in ("rho", "sigma")) == fs.BASE[:2]
            and fs.LINK == (1, 0.5, 0.01), "Scope drift")
    bank, paired, inputs = load_inputs(ex)
    extra = family(bank)
    draws = np.hstack([fs.shock_draws(seed, PLAN["replications_per_seed"]) for seed in PLAN["seeds"]])
    means = {}
    metrics, paths, decision = [], [], {}
    for target, baseline in PLAN["baseline"].items():
        for x in fs.PLAN[target]:
            key = point(target, x)
            if key not in means:
                means[key] = wealth_response(key, bank[key])
        cases = scenarios(target, bank, paired, draws, means)
        for method in PLAN["methods"]:
            evaluate(target, method, cases, bank, means, metrics, paths)
        for control in PLAN["controls"]:
            evaluate(target, control, cases[:1], bank, means, metrics, paths)
        control = fs.observed(fs.raw_load(bank[fs.BASE]), NO_FEEDBACK) @ draws
        evaluate(target, "PQBM_known", [("no_feedback", baseline, 0.0, control)],
                 bank, means, metrics, paths, no_feedback=True)
        decision[target] = {}
        for method in PLAN["methods"]:
            matched = [m for m in metrics if m["target"] == target and m["method"] == method and m["required"]]
            require(len(matched) == len(cases) == 8, "Missing scenarios")
            decision[target][method] = all(m["passed"] for m in matched)
    require(hashes == fingerprints(FILES), "Inputs changed")
    return dict(
        plan=PLAN, scope_sha256_lf=digest(SPEC, True), inputs=inputs,
        off_grid_checks=extra, metrics=metrics, decision=decision,
        can_reconsider_joint=all(all(v.values()) for v in decision.values()),
        history_fitted=False, new_joint_fit=False, nonlinear_likelihood_fitted=False,
    ), {"solo_metrics.csv": metrics, "solo_paths.csv": paths}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ex", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    dest = private_directory(args.out)
    summary, tables = run(args.ex)
    finish(dest, dict(summary, sha256_lf=fingerprints(FILES)), tables)
    print(summary["decision"])
