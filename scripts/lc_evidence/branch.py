"""Early conditional moments of the common frozen policy via finite summation.

For fixed non-collateral signs, holding the collateral shock at its most
restrictive sign preserves controls on this slack branch. Check sign pairing and
both current and successor margins. Recover both conditioning experiments from
one tree including every subsequent non-collateral sign, without resampling.
"""

import argparse
from importlib import import_module
from math import fsum
from pathlib import Path

import numpy as np

from . import collocate, projection
from .disk import LEGACY
from .record import (
    VERIFY,
    audit,
    check_hashes,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    rows,
    write_json,
)

tree = import_module("cost_tree")
FILES = [
    *projection.FILES,
    LEGACY / "cost_tree.py",
    LEGACY / "cost_tree_design.json",
    LEGACY / "verify_settled.py",
    Path(__file__).resolve(),
    audit("projection"),
]
SAVED = VERIFY / "lc_evidence_branch_20261216.csv"
TARGETS = {"demand": 0, "cost": 1}


def identities(integrated, p):
    idx = {(r["target"], r["h"], r["variable"]): r["response"] for r in integrated}
    result = {}
    for k, j in TARGETS.items():

        def d(h, field, k=k):
            return idx[k, h, field]

        errors = []
        for h in range(p.construction_lag + 1):
            errors.append(
                {
                    "target": k,
                    "h": h,
                    "price": d(h, "P") - fsum(d(h, item) for item in tree.PRICE),
                    "quantity": d(h, "Q") - d(h, "flexible") - d(h, "committed"),
                    "procurement": d(h, "committed") - (d(h - 1, "C") if h else 0.0),
                    "bring_online": d(h, "K_e")
                    - (p.ramp_weights[0] * d(0, "J") if h == p.construction_lag else 0.0),
                    "basis": d(h, "F") - d(h, "P") - d(h, "basis"),
                    "pricing": d(h, "expected_spot") - d(h, "F") - d(h, "premium"),
                    "tower": d(h, "expected_spot") - d(h + 1, "P") if h < p.construction_lag else 0.0,
                    "positions": fsum(d(h, f"H_{who}") for who in "IDF"),
                    "cost": d(h, "production_resources")
                    - fsum(d(h, item) for item in ("input_total", "load_total", "adjustment_total")),
                    "logshock": d(h, p.shock_names[j]) - p.shock_scales[j] * p.shock_persistence[j] ** h,
                }
            )
        maxgap = {field: max(abs(r[field]) for r in errors) for field in list(errors[0])[2:]}
        require(
            maxgap["price"] < tree.TOL and max(t for key, t in maxgap.items() if key != "price") < 2e-12,
            "Accounting",
        )
        result[k] = maxgap
    return result


def compute(source, policy, out):
    folder = private_directory(out)
    m, meta = collocate.load(source, policy)
    require(
        projection.verify()["policy"] == meta
        and m.p.construction_lag == 3
        and m.risk_scale == tree.SCALE
        and list(tree.H) == [0, 1, 2, 3]
        and tree.TOL == projection.PLAN["tolerance"],
        "Wrong policy or timing",
    )
    require(
        m.p.shock_persistence[3] >= 0
        and np.all(m.eps[1::2, 3] == 1)
        and np.all(m.eps[::2, 3] == -1)
        and np.array_equal(m.eps[::2, :3], m.eps[1::2, :3]),
        "Collateral pairing",
    )
    layer = [(s, [np.asarray(path[0])]) for _, s, path in tree.start(m)]
    summary = []
    combined = []
    details = []
    bad = []
    for h in tree.H:
        require(len(layer) == 8 ** (h + 1), "Incomplete history set")
        nxt = []
        min_margin = {}
        high = {}
        points = []
        scalar = 0
        for i, (s, path) in enumerate(layer):
            values, children, ev, ok = tree.observe(m, s, h, i)
            if not ok:
                bad.append(
                    {
                        "h": h,
                        "seq": [x.tolist() for x in path],
                        "state": s.as_dict(),
                        "raw": ev["residuals"],
                        "domain": ev["domain_errors"],
                    }
                )
            if values is None:
                write_json(folder / "domain_failure.json", bad)
                raise ValueError("Domain failure. No unconditional average.")
            require(ev["branch_count"] == 16 and len(ev["residuals"]) == 431, "Incomplete original audit")
            for name, value in values["limits"].items():
                min_margin[name] = min(min_margin.get(name, np.inf), float(value))
            for name, value in values["errors"].items():
                high[name] = max(high.get(name, 0.0), abs(float(value)))
            scalar += int(values["scalar"])
            w = 1 / (1 + np.exp(-np.log(m.p.omega_bar / (1 - m.p.omega_bar)) - s.z[0]))
            fields = {**values["values"], "z_omega": s.z[0], "omega": w}
            item = {
                "h": h,
                "history": "s" + "".join("+" if z > 0 else "-" for e in path for z in e),
                **fields,
                "raw": float(ev["max_abs_residual"]),
                "passed": ok,
            }
            points.append(item)
            if h < tree.H[-1]:
                nxt.extend((children[k], [*path, m.eps[k]]) for k in range(1, 16, 2))
        for target, j in TARGETS.items():
            arm = [
                {**point, "sign": int(path[0][j])} for point, (_, path) in zip(points, layer, strict=True)
            ]
            combined.extend({"target": target, **r} for r in tree.delta_pair(arm, list(fields)))
        details += points
        summary.append(
            {
                "h": h,
                "unique": len(points),
                "law_histories": 16 ** (h + 1),
                "audited_parents": len(points),
                "continuation_branches": 16 * len(points),
                "complete": all(r["passed"] for r in points),
                "maximum": max(r["raw"] for r in points),
                "minima": min_margin,
                "account": high,
                "scalar_check": scalar,
            }
        )
        layer = nxt
        print(h, len(points), len(bad), flush=True)
    reconciliation = identities(combined, m.p)
    write_json(folder / "failures.json", bad)
    report = {
        "sha256_lf": fingerprints(FILES),
        "frozen": digest(policy / "policy.json"),
        "method": "Conditional means of both signs, one half their difference. Exact summation over sign combinations given this numerical approximation. Collateral histories share controls. A tight sign representative is used only after checking monotonic requirements and strict slack. Every parent has all 16 evaluated children.",
        "checks": summary,
        "tower_and_accounting": reconciliation,
        "failed": len(bad),
        "finite_pass": not bad,
        "failure_digest": digest(folder / "failures.json"),
        "unseen_histories_claimed": False,
        "parameter_inference": False,
        "global_claim": False,
        "interpretation": "Quantity, price, investment and risk decompositions are accounting equalities within a single equilibrium approximation. Nominal residual tolerance does not bound the approximation error of any variable. No isolated causal effects.",
    }
    return finish(folder, report, {"全树条件均值.csv": combined, "分支核算.csv": details})


def verify():
    r = read(audit("branch"))
    check_hashes(r, FILES)
    require(digest(SAVED, True) == r["local_sha256"]["全树条件均值.csv"], "Synthetic summary")
    require(
        [x["audited_parents"] for x in r["checks"]] == [8, 64, 512, 4096]
        and r["finite_pass"] == all(x["complete"] for x in r["checks"]),
        "Missing layer",
    )
    t = rows(SAVED)
    require({z["target"] for z in t} == set(TARGETS), "Missing shock")
    for item in t:
        item["h"] = int(item["h"])
        item["response"] = float(item["response"])
        u, v, b = (float(item[k]) for k in ("plus", "minus", "base"))
        require(
            abs(item["response"] - (u - v) / 2) < 2e-12 and abs(b - (u + v) / 2) < 2e-12, "Conditional law"
        )
    from model.dsge.parameters import Parameters

    identities(t, Parameters())
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("frozen", "policy", "out"):
        cli.add_argument("--" + arg, type=Path)
    a = cli.parse_args()
    paths = [a.frozen, a.policy, a.out]
    require(all(paths) or not any(paths), "Specify all paths")
    report = compute(*paths) if all(paths) else verify()
    print(report["finite_pass"], report["failed"])
