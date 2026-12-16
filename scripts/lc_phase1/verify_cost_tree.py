"""Regroup public tree summaries or replay all saved sign classes without fitting."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean

from cost_tree import (
    DESIGN,
    DOC,
    PERCENT,
    PRICE,
    SPEC,
    TOL,
    digest,
    fingerprint,
    require,
)

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "docs/validation"
INDEX = FILES / "lc_phase1_tree_20261216.json"
CSV = FILES / "lc_phase1_tree_responses_20261216.csv"
LINEAR = ROOT / "results/local_stochastic/irf_sigma_0p01.csv"


def read(f):
    with f.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def near(a, b, t=5.0e-13):
    require(isclose(float(a), float(b), rel_tol=0.0, abs_tol=t), (a, b))


def review(raw):
    rows = {(int(r["h"]), r["variable"]): r for r in raw}
    keys = {k for h, k in rows}
    require(len(rows) == len(raw) == 4 * len(keys), "row coverage")
    linear = {
        int(r["month"]): r
        for r in read(LINEAR)
        if r["shock"] == "z_m" and float(r["sigma"]) == DESIGN["scale"]
    }
    out = []
    for h in DESIGN["horizon"]:

        def get(k, col="response", period=h):
            return float(rows[period, k][col])

        for key in keys:
            near(get(key), 0.5 * (get(key, "plus") - get(key, "minus")))
            near(get(key, "base"), 0.5 * (get(key, "plus") + get(key, "minus")))
            if key in PERCENT:
                near(get(key, "percent_of_unconditional"), 100 * get(key) / get(key, "base"))
            else:
                require(not rows[h, key]["percent_of_unconditional"], key)
        near(get("P"), sum(get(k) for k in PRICE), TOL)
        near(get("expected_spot") - get("premium"), get("F"))
        near(get("Q"), get("committed") + get("flexible"))
        near(get("committed"), get("C", period=h - 1) if h else 0.0)
        near(get("K_e"), 0.0 if h < 3 else 0.45 * get("J", period=0))
        for mode in ("base", "plus", "minus"):
            near(get("I", mode), 0.0)
            if h < 3:
                near(get("expected_spot", mode), get("P", mode, h + 1))
        for name in ("P", "F", "Q", "J", "K_e", "C", "basis", "premium"):
            key = {"K_e": "K_effective", "premium": "first_order_premium"}.get(name, name)
            first = float(linear[h][key + "_change"])
            out.append(
                {
                    "h": h,
                    "variable": name,
                    "linear_change": first,
                    "tree_change": get(name),
                    "difference": get(name) - first,
                }
            )
    return out


def initial_check(frozen, raw, info):
    from check_settled import load_frozen

    from model.dsge.shocks import kernel

    m, b = load_frozen(frozen)
    require(b["policy_sha256"] == info["tree"]["policy_sha256"], "initial policy")
    points = []
    for _, eps in kernel(m.p):
        x = m.base.copy()
        x[:4] = m.p.shock_scales * eps
        s = m.unpack_state(x)
        a = m.audit(None, s)
        require(a["passed"], "failed h0 recheck")
        c = m.choice(None, s)
        points.append(
            {
                "sign": eps[1],
                "P": c.spot,
                "F": c.forward,
                "Q": c.q,
                "C": c.commitment,
                "J": c.investment,
                "premium": a["diagnostics"]["risk_premium"],
                "peak": a["max_abs_residual"],
            }
        )
    gaps = []
    for x in raw:
        if x["h"] == "0" and x["variable"] in ("P", "F", "Q", "C", "J", "premium"):
            for key, sign in [("plus", 1.0), ("minus", -1.0)]:
                gaps.append(
                    abs(float(x[key]) - fmean(t[x["variable"]] for t in points if t["sign"] == sign))
                )
    rec = info["current_sign_check"]
    require(rec["tested"] == len(points) == 16 and len(gaps) == 12, "initial sign coverage")
    near(rec["largest_mean_difference"], max(gaps))
    near(rec["raw_peak"], max(t["peak"] for t in points))


def verify(folder=None, frozen=None):
    info = json.loads(INDEX.read_text(encoding="utf8"))
    audit = info["tree"]
    s = json.loads(DOC.read_text(encoding="utf8"))
    require(
        s["validation"]["sampled_gate"] and audit["policy_sha256"] == s["build"]["policy_sha256"], "policy"
    )
    require(
        digest(DOC) == audit["input_validation_sha256_lf"] and digest(SPEC) == audit["design_sha256_lf"],
        "inputs",
    )
    require(digest(Path(__file__).with_name("cost_tree.py")) == audit["code_sha256_lf"], "generator")
    require(
        digest(Path(__file__)) == info["verifier_sha256_lf"] and digest(LINEAR) == info["linear_sha256_lf"],
        "source",
    )
    require(digest(CSV) == audit["outputs"]["responses.csv"], "summary")
    require(audit["complete"] and not audit["n_failures"], "unsuccessful cases")
    raw = read(CSV)
    if frozen:
        initial_check(frozen, raw, info)
    require(review(raw) == info["linear_comparison"], "first-order comparison")
    for h, r in enumerate(audit["levels"]):
        count = 8 ** (h + 1)
        require(
            r["raw_peak"] <= TOL and r["failures"] == 0 and min(r["minimum"].values()) > 0.0, "original gate"
        )
        require(
            r["full_histories"] == 16 ** (h + 1) and r["evaluations"] == count == r["representatives"],
            "counts",
        )
        if folder:
            data = read(folder / f"level_{h}.csv")
            require(len(data) == count == len({e["history"] for e in data}), "duplicate paths")
            require(all(e["passed"] == "True" for e in data), "failure")
            for rec in (x for x in raw if int(x["h"]) == h):
                for field, sign in (("plus", "1"), ("minus", "-1"), ("base", None)):
                    near(
                        fmean(float(t[rec["variable"]]) for t in data if sign is None or t["sign"] == sign),
                        rec[field],
                    )
    if folder:
        for name, expected in audit["outputs"].items():
            require(fingerprint(folder / name) == expected, name)
    print(
        json.dumps(
            {
                "sign_classes": audit["sign_history_classes"],
                "histories": audit["histories_represented"],
                "local_rows_regrouped": bool(folder),
                "summary_rows": len(raw),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--frozen", type=Path)
    args = p.parse_args()
    verify(args.folder, args.frozen)
