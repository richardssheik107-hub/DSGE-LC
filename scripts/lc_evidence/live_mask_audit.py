"""Independent #376 calendar and numerical audit from unprojected levels and state recursions."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from . import live_mask as spec
from .record import (VERIFY, check_hashes, close, fingerprints, finish, intake, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY / "lc_evidence_live_mask_audit_20261225.json"
FILES = list(dict.fromkeys([Path(__file__).resolve(), *spec.FILES, spec.OUT]))
SAMPLE = [0, 511, 1023, 1535, 2047]
ACTIVE = {"common": [0, 1, 2, 3], "slots": [0, 1, 2, 3, 4, 5],
          "arrivals": [0, 1, 2, 3, 6, 7], "both": list(range(8)), "rescaled16": [0, 1, 2, 3]}


def raw_calendar(study, interval):
    home = study / "第一阶段_产业依据与方程检验/研究复核"
    labels = [date.fromisoformat(r["date"]) for r in intake(home, "lc_inventory.csv")]
    sequence = sorted({str(x)[:7] for x in labels if x >= date(2024, 5, 1)})
    levels = [max(x for x in labels if str(x)[:7] == month) for month in sequence]
    closed = set()
    for z in read(spec.week.OUT)["events"]["timeline"]:
        d = date.fromisoformat(z["last"]) + timedelta(days=1)
        while d < date.fromisoformat(z["reopened"]):
            closed.add(d)
            d += timedelta(days=1)
    require(len(levels) == len(interval)+1 == 17, "Observation count")
    flags = {k: [] for k in "HLW"}
    for a, b, r in zip(levels, levels[1:], interval):
        subset = [x for x in labels if a < x <= b]
        require((str(a), str(b), str(b)[:7], len(subset)) ==
                (r["start"], r["end"], r["month"], int(r["weeks"])), "Raw labels")
        covered = {x.isocalendar()[:2] for x in [a, *subset]}
        cal = [a+timedelta(days=t) for t in range(1, (b-a).days+1)]
        h = bool(closed.intersection(cal))
        l = max((y-x).days for x, y in zip([a, *subset], subset)) > 7
        w = any(d.isocalendar()[:2] not in covered for d in cal)
        for k, value in zip("HLW", (h, l, w)):
            require(int(r[k]) == value, "Date classification")
            flags[k].append(value)
    return {k: np.array(v) for k, v in flags.items()}


def blocks(v, key, flags):
    """Work in separate row blocks, with no full projection matrix."""
    mode, _, group = key.partition("_")
    chosen = [np.ones(len(v), dtype=bool)] if mode == "all" else [~flags[group]]
    if mode == "within":
        chosen.append(flags[group])
    a = [v[c]-np.mean(v[c], axis=0) for c in chosen]
    return np.concatenate(a, axis=0)/np.sqrt(sum(len(x)-1 for x in a))


def history(table, name):
    spot, tag = name.split("_")

    def f(k):
        return np.log([r[k] for r in table])

    return np.column_stack((np.diff(f(spot)-f("cpi")), np.diff(f("q")), np.diff(f("U")),
                            np.diff(f("D")), (f(tag+"1")-f(spot))[1:], (f(tag+"2")-f(tag+"1"))[1:]))


def six(x):
    change = x[1:]-x[:-1]
    return np.stack([change[:, 5], change[:, 4], change[:, 8], change[:, 17],
                     x[1:, 6]-x[1:, 5], x[1:, -1]-x[1:, 6]], axis=1)


def recursions(z):
    t, w, m = (z[k] for k in ("T", "W", "M"))
    states = np.zeros((len(w), 37, w.shape[1]))
    mapping = []
    for i in range(37):
        states = np.einsum("ij,jtk->itk", t, states)
        states[:, i, :] += w
        if i >= 20:
            mapping.append(np.einsum("ij,jtk->itk", m, states))
    raw = six(np.asarray(mapping))
    require(np.abs(raw[..., 3]).max() < 1e-13, "Collateral response")
    return np.delete(raw, 3, axis=-1)


def sample(z, label):
    seed, n = (202612251870, 46) if label == "rescaled16" else (202612251869, 37)
    tape = np.random.default_rng(seed).choice([-1., 1.], size=(2048, n, 8))[SAMPLE][:, :, ACTIVE[label]]
    x = np.zeros((len(z["W"]), len(SAMPLE)))
    measured = []
    for t in range(37):
        x = z["T"] @ x + z["W"] @ tape[:, t, :].T
        if t >= 20:
            measured.append(z["M"] @ x)
    return six(np.asarray(measured))


def standardize(raw, y):
    v = np.sqrt(np.diag(y))
    return raw/v[:, None, None], y/v[:, None]/v[None, :]


def independent(op, target):
    mat = np.column_stack([(a@a.T).ravel() for a in op.transpose(2, 0, 1)])
    mat = mat/np.linalg.norm(mat, axis=0)
    sol = lsq_linear(mat, target.ravel(), method="bvls", bounds=(0, np.inf),
                     tol=1e-13, max_iter=500)
    require(sol.success and sol.optimality < 1e-8, "Alternative independent optimization")
    return float(np.linalg.norm(sol.fun)/np.linalg.norm(target))


def check_witness(raw, y, item, w):
    op, target = standardize(raw, y)
    denom = np.linalg.norm(target)
    factor, dual = (np.array(json.loads(w[k])) for k in ("factor", "dual"))
    # No inherited QR coordinates. Evaluate the full submitted factor on the dated coefficients.
    pred = (op@factor).reshape(6, -1)
    upper = np.linalg.norm(target-pred@pred.T)/denom
    original = op.reshape(6, -1)
    fixed = np.linalg.norm(target-original@original.T)/denom
    floor = np.trace(target@dual.T)/denom
    dual_size = np.linalg.norm(dual)
    flat = op.reshape(-1, op.shape[-1])
    u, singular, _ = np.linalg.svd(flat / np.linalg.norm(flat, axis=0), full_matrices=False)
    a = u.reshape(op.shape)
    reprice = np.einsum("ita,ij,jtb->ab", a, dual, a, optimize=True)
    high = np.linalg.eigvalsh(.5*(reprice+reprice.T))[-1]
    ind = independent(op, target)
    error = max(abs(float(item[k])-val) for k, val in
                dict(ind=ind, lo=floor, hi=min(ind, upper), psd=upper, fixed=fixed).items())
    require(error < 1e-7 and dual_size < 1+1e-10 and high < 1e-8 and singular[-1] > 1e-12,
            "Independent witness validation")
    # Subtract a numerical allowance before making a strict positivity assertion.
    penalty = max(0., high)+1e-10
    corrected = dual-penalty*np.eye(6)
    adjusted_floor = np.sum(corrected*target)/np.linalg.norm(corrected)/denom
    return dict(error=float(error), adjoint=float(high), corrected=float(adjusted_floor))


def alternative_policies(local, other, artifacts):
    for j, (label, number) in enumerate(zip(spec.CASES, [1, 10, 19, 28, 16])):
        if j < 4:
            rec, z = spec.cone.stats.buf.load(local / str(j), number)
        else:
            rec, z = spec.scale.record(other, 4, number, fingerprints(spec.scale.sc.FILES))
        require(rec["artifact"] == artifacts[label], "Alternate policy archive")
        yield label, z


def audit(study, local, other, origin):
    cert = read(spec.OUT)
    check_hashes(cert, spec.FILES)
    require(read(origin / "audit.json") == cert, "Archive generation")
    docs = {k: rows(origin/k, v) for k, v in cert["local_sha256"].items()}
    flags = raw_calendar(study, docs["intervals.csv"])
    market = spec.cone.stats.split.load(study)[10]
    measured = {k: history(market, k) for k in ("spot_close", "spot_settle", "wind_close")}

    def grouped(name):
        data = docs[name+".csv"]
        answer = {(r["case"], r["mask"], r["clock"]): r for r in data}
        require(len(answer) == len(data) == 105, "Unique case keys")
        return answer

    estimates, witnesses = grouped("comparisons"), grouped("witnesses")
    draws = docs["draws.csv"]
    require(len(draws) == 2048, "Short windows")
    summaries = {(r["case"], r["mask"]): r for r in cert["market"]}
    errors, bench = [], []
    for label, z in alternative_policies(local, other, cert["artifacts"]):
        response = recursions(z)
        scenarios = sample(z, label)
        for key in spec.MASKS:
            v = blocks(response, key, flags)
            g = v.transpose(1, 2, 0, 3).reshape(6, -1, v.shape[-1])
            for clock, x in measured.items():
                residual = blocks(x, key, flags)
                y = residual.T@residual
                tag = (label, key, clock)
                a, b = estimates.pop(tag), witnesses.pop(tag)
                rep = check_witness(g, y, a, b)
                errors.append(dict(case=label, mask=key, clock=clock, **rep))
                main = summaries[label, key]
                if clock == "spot_close":
                    for field in ("lo", "hi", "fixed", "ind"):
                        close(float(a[field]), main[field])
                    keep = residual[:, [3, 5]]
                    h = residual[:, :2]
                    eq = keep-h@np.linalg.lstsq(h, keep, rcond=None)[0]
                    ratios = eq/np.linalg.norm(eq, axis=0)
                    close(float(ratios[:, 0]@ratios[:, 1]), cert["historical"][key]["ds"])
                else:
                    close(float(a["lo"]), main["wind_lo" if clock == "wind_close" else "settle_lo"])
            p = blocks(scenarios, key, flags)
            all_values = np.array([float(x[label+"_"+key]) for x in draws])
            summary = cert["simulation"][label][key]
            require(int((all_values >= main["ind"]).sum()) == summary["exceed"] and
                    np.quantile(all_values, [.05, .5, .95, .99]).tolist() == summary["q"],
                    "Simulation frequencies")
            for i, ix in enumerate(SAMPLE):
                centered = p[..., i]
                discrepancy = independent(*standardize(g, centered.T@centered))
                bench.append(abs(discrepancy-all_values[ix]))
    require(not estimates and not witnesses and len(bench) == 175 and max(bench) < 1e-8, "Coverage")
    result = dict(sha256_lf=fingerprints(FILES), cases=len(errors), calendar_links=len(market)-1,
                  simulation_frequencies=len(summaries), simulation_checks=len(bench),
                  simulation_indices=SAMPLE, max_sample_error=max(bench),
                  max_witness_error=max(v["error"] for v in errors),
                  max_dual_eigen=max(v["adjoint"] for v in errors),
                  min_corrected_floor=min(v["corrected"] for v in errors))
    return result, {"witness_check.csv": errors}


def main():
    p = argparse.ArgumentParser()
    for arg in ("study", "local", "other", "origin", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    r, t = audit(args.study, args.local, args.other, args.origin)
    result = finish(private_directory(args.out), r, t)
    if args.public:
        write_json(OUT, result)
    else:
        require(result == read(OUT), "Audit replay mismatch")
    print({k: v for k, v in r.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
