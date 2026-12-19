"""Information bounds for noisy linear sign panels. No historical input or model fit."""
import argparse
from fractions import Fraction
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from . import solo_recovery as solo
from .record import (HERE, VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require)

fs = solo.fs
SPEC = HERE / "info_test_scope.json"
PLAN = read(SPEC)
PARENT = VERIFY / "lc_evidence_structure_20261219.json"
REF = VERIFY / "lc_evidence_info_test_20261219.json"
FILES = list(dict.fromkeys([*solo.FILES, PARENT, SPEC, Path(__file__).resolve()]))
GOAL = solo.PLAN["min_near"]
CRITICAL = float((2 * ndtri(GOAL)) ** 2)


def inputs(ex):
    prior = read(PARENT)["solo"]
    require(prior["scope_sha256_lf"] == digest(solo.SPEC, True) and fs.T == 35 and GOAL == .8, "Design")
    bank, receipt = solo.kernels.load_bank(Path(ex) / "08_参数恢复/线性载荷")
    require(receipt == solo.recovery.verify()["bank"] and receipt["kernels"] == prior["inputs"]["kernels"],
            "Impulse source")
    extra = solo.family(bank)
    for target, xs in PLAN["additional"].items():
        require(PLAN["truths"][target] == [solo.PLAN["baseline"][target], *solo.PLAN["holdouts"][target]],
                "Truth drift")
        for x in xs:
            key = solo.point(target, x)
            require(key not in bank and x not in fs.PLAN[target], "Probes are analytical only")
            bank[key], record = solo.kernels.solve_one(key)
            extra.append({k: v.item() if isinstance(v, np.generic) else v for k, v in record.items()})
    return bank, extra


def separation(target, a, b):
    """Disjoint continuous hit regions, disjoint only on the estimator grid, or neither."""
    margin = solo.PLAN["tolerance"][target] + solo.PLAN["roundoff"]
    upper = a + (margin if target == "rho" else a * margin)
    lower = b - (margin if target == "rho" else b * margin)
    if upper < lower:
        return "continuous"
    return "grid_only" if not any(lower <= x <= upper for x in fs.PLAN[target]) else None


def blocks(mask):
    """An adjacent-difference row space consists of centered levels in each connected run."""
    groups = []
    for row in mask:
        i, j = np.flatnonzero(row)
        require(j == i + 1 and row[i] == -1 and row[j] == 1, "Adjacent difference")
        if not groups or groups[-1][-1] != i:
            groups.append([int(i)])
        groups[-1].append(int(j))
    return groups


def components(panel):
    left, right, noise, mode = PLAN["panels"][panel]
    all_dates = [list(range(fs.T))]
    if mode != "only":
        for k in "PQ":
            yield k, all_dates, 1, 1, fs.PLAN["errors"][k]
        yield "B", [list(np.argmax(fs.DATES["B"], axis=1))], 1, 1, fs.PLAN["errors"]["B"]
    if mode != "none":
        mask = all_dates if mode == "full" else blocks(fs.DATES["M"])
        yield "M", mask, left, right, noise


def exact_sum(a, b, groups, noise, center):
    """Exact rational projected norm from binary64 level loadings, before difference transforms."""
    if not np.any(a) and not np.any(b):
        return Fraction()
    # Use a common dyadic denominator and integer sums, avoiding a floating inversion.
    idx = [i for block in groups for i in block]
    rationals = [float(v).as_integer_ratio() for v in np.r_[a[idx].ravel(), b[idx].ravel()]]
    den = max(d for _, d in rationals)
    x = np.array([n * (den // d) for n, d in rationals], dtype=object).reshape(2, len(idx), -1)
    diff = x[0] - x[1]
    start, value = 0, Fraction()
    for block in groups:
        d = diff[start:start + len(block)]
        value += int((d * d).sum())
        if center:
            sums = d.sum(axis=0)
            value -= Fraction(int((sums * sums).sum()), len(block))
        start += len(block)
    return value / (den * Fraction(noise)) ** 2


def distance(left, right, panel, exact=False):
    """Remove the shared observed P from M before whitening. No exposure to the innovation signs."""
    values = dict.fromkeys(fs.LABELS, 0)
    for label, groups, a, b, noise in components(panel):
        k = fs.LABELS.index(label)
        lo, hi = a * left[k], b * right[k]
        center = label != "B"
        if exact:
            values[label] = exact_sum(lo, hi, groups, noise, center)
        else:
            total = 0.0
            for g in groups:
                v = lo[g] - hi[g]
                if center:
                    v -= v.mean(axis=0)
                total += float(np.sum(v ** 2)) / noise ** 2
            values[label] = total
    return values


def certificate(z):
    """Sufficient exact test for Phi(sqrt(z)/2) < 0.8 without a floating normal CDF.

    For x>=0 integrate exp(-t^2/2) <= 1-t^2/2+t^4/8. Then use pi > 3.14.
    """
    u = z / 4
    return bool(u * (1 - u / 6 + u ** 2 / 40) ** 2 < Fraction(9, 100) * Fraction(628, 100))


def evaluate_bounds(bank):
    rows, selected = [], []
    for target in PLAN["truths"]:
        grid = sorted(set(fs.PLAN[target] + PLAN["truths"][target] + PLAN["additional"][target]))
        raw = {x: fs.raw_load(bank[solo.point(target, x)])[:, :, :fs.SHOCKS] for x in grid}
        for panel in PLAN["panels"]:
            group = []
            for a, b in combinations(grid, 2):
                kind = separation(target, a, b)
                if kind is None:
                    continue
                d = distance(raw[a], raw[b], panel)
                z = sum(d.values())
                critical = None
                if panel == "original":
                    critical = 100 * sqrt(max(0., CRITICAL - d["P"] - d["Q"] - d["B"]) / d["M"])
                group.append(dict(target=target, panel=panel, left=a, right=b, separation=kind,
                                  upper=float(ndtr(sqrt(z) / 2)), d2=z, necessary_ratio=critical, **d))
            minimum = min((r for r in group if r["separation"] == "continuous"), key=lambda r: r["upper"])
            for row in group:
                a, b = row["left"], row["right"]
                row["minimum_continuous"] = row is minimum
                row["focus"] = [a, b] in PLAN["focus"][target]
                row["exact_below_goal"] = None
                rows.append(row)
                if row is minimum or row["focus"]:
                    z = sum(distance(raw[a], raw[b], panel, exact=True).values())
                    close(float(z), row["d2"])
                    row["exact_below_goal"] = certificate(z)
                    selected.append(row)
    return selected, rows

def correction(C, U):
    """Log-density ratios for replacing one Gaussian innovation at a time by a sign.

    C is a whitened loading matrix, U the whitened observations. For column c,
    residual covariance I - cc' has determinant 1-t and inverse I+cc'/(1-t).
    """
    leverage = np.sum(C * C, axis=0)[:, None]
    require(np.min(1 - leverage) > 0, "Singular conditional mixture")
    proj = C.T @ U
    scaled = proj / (1 - leverage)
    logcosh = np.logaddexp(scaled, -scaled) - np.log(2.)
    return (logcosh - .5 * (np.log1p(-leverage) + (proj ** 2 + leverage) / (1 - leverage))).sum(axis=0)


def search(bank, data, target, method):
    losses = np.full((2, data.shape[1]), np.inf)
    fits = np.full_like(losses, np.nan)
    for x in fs.PLAN[target]:
        raw = fs.raw_load(bank[solo.point(target, x)])
        for link in fs.method_link(method):
            matrix = fs.observed(raw, link)
            base, w, _ = fs.criterion(matrix, data)
            bonus = correction(w @ matrix[:, 1:fs.SHOCKS:4], w @ data)
            current = np.stack([base, base - bonus])
            require(np.isfinite(current).all(), "Invalid candidate")
            better = current < losses
            fits[better] = x
            losses[better] = current[better]
    require(np.isfinite(fits).all(), "Incomplete search")
    return fits


def compare(bank):
    reps = PLAN["per_seed"]
    draws = np.hstack([fs.shock_draws(seed, reps) for seed in PLAN["seeds"]])
    scores, paths = [], []
    for target, truths in PLAN["truths"].items():
        samples = np.hstack([fs.observed(fs.raw_load(bank[solo.point(target, x)])) @ draws for x in truths])
        for method in solo.PLAN["methods"]:
            fits = search(bank, samples, target, method)
            for x, est in zip(truths, np.split(fits, len(truths), axis=1), strict=True):
                key = dict(target=target, truth=x, method=method)
                base, sign = [solo.score(target, v[:, None], x) for v in est]
                change = sign[2].astype(int) - base[2].astype(int)
                scores.append(dict(
                    **key, gain=float(change.mean()), se=float(np.std(change, ddof=1) / sqrt(len(change))),
                    won=int((change > 0).sum()), lost=int((change < 0).sum()),
                    **{f"{k}_{name}": value for k, results in [("base", base), ("sign", sign)]
                       for name, value in results[0].items()},
                ))
                for i, (a, b) in enumerate(est.T):
                    paths.append(dict(**key, seed=PLAN["seeds"][i // reps], path=i % reps,
                                      base=a, sign=b, change=int(change[i])))
    return scores, paths


def build(ex):
    fingerprints0 = fingerprints(FILES)
    bank, probes = inputs(ex)
    highlights, bounds = evaluate_bounds(bank)
    scores, paths = compare(bank)
    improved = all(m["gain"] > 0 for m in scores if m["truth"] == solo.PLAN["baseline"][m["target"]])
    report = dict(
        plan=PLAN, probes=probes, certificates=highlights, scores=scores, sha256_lf=fingerprints0,
        promote=improved and all(m["sign_passed"] for m in scores), history_fitted=False, new_joint=False,
        replaces_previous_gate=False, exact_likelihood=False,
    )
    require(fingerprints0 == fingerprints(FILES), "Source drift")
    return report, {"bounds.csv": bounds, "scores.csv": scores, "paths.csv": paths}


def verify():
    r = read(REF)
    check_hashes(r, FILES)
    require(r["plan"] == PLAN and not r["history_fitted"] and not r["new_joint"], "Scope")
    require(len(r["scores"]) == 16 and len(r["certificates"]) == 49, "Incomplete designs")
    for item in r["certificates"]:
        close(sum(item[k] for k in fs.LABELS), item["d2"])
        close(float(ndtr(sqrt(item["d2"]) / 2)), item["upper"])
        require(not item["exact_below_goal"] or item["upper"] < GOAL, "Bound")
    for item in r["scores"]:
        close(item["sign_near"] - item["base_near"], item["gain"])
        require(item["sign_hits"] - item["base_hits"] == item["won"] - item["lost"], "Paired gains")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ex", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.ex) == bool(args.out), "Supply both paths")
    if args.ex:
        record, tables = build(args.ex)
        finish(private_directory(args.out), record, tables)
        if REF.exists():
            reference = read(REF)
            reference.pop("oracle")
            require(record == reference, "Receipt changed")
    else:
        record = verify()
    print(len(record["scores"]), len(record["certificates"]), record["promote"])
