"""Build a portable Chinese research console from public, fingerprinted evidence only."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path

from .record import (
    HERE,
    ROOT,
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
)

KEYS = [
    "cost",
    "carry",
    "capacity",
    "project_case",
    "investment",
    "stress",
    "recovery",
    "sensitivity",
    "projection",
    "support",
    "sample",
    "span",
    "branch",
    "domains",
    "response",
    "recover_pair",
    "sign_history",
    "signs",
    "anju",
    "joint_input",
    "rates",
    "clock",
    "material",
    "joint_market",
    "account",
]
NAMES = [
    "投入代理",
    "库存价格约束",
    "有效产能",
    "永兴工程",
    "投资条件",
    "旧压力路径",
    "参数恢复",
    "测量精度",
    "有理展开",
    "逐项量级",
    "旧政策样本",
    "联合限制",
    "四期全树",
    "政策验证",
    "机制响应",
    "配对恢复",
    "逐月四臂",
    "方向判断",
    "安居工程",
    "投入与投资",
    "贴现尺度",
    "报告日期",
    "物量边界",
    "联合边界",
    "主体方程分项",
]
CSV = {
    "response": "独立样本响应.csv",
    "branch": "全树条件均值.csv",
    "signs": "方向识别.csv",
    "account": "方程响应分项.csv",
}
TEMPLATE = HERE / "overview.html"
GUIDE = HERE / "README.md"
FILES = [
    Path(__file__).resolve(),
    TEMPLATE,
    HERE / "render_charts.py",
    GUIDE,
    *[audit(k) for k in KEYS],
    *[audit(k).with_suffix(".csv") for k in CSV],
]
METRICS = [
    "P",
    "F",
    "Q",
    "C",
    "J",
    "K_e",
    "I",
    "basis",
    "premium",
    "expected_spot",
    "flexible",
    "committed",
    "omega",
    "m",
]
OUTPUT = "研究核验总览.html"


def checked():
    """Read every input digest, including the policies referenced by the numerical receipts."""
    records = {}
    checks = {}
    for key in KEYS:
        v = read(audit(key))
        for f, h in v["sha256_lf"].items():
            p = (ROOT / f).resolve()
            require(p.is_relative_to(ROOT.resolve()), "Require repository-relative source")
            if p not in checks:
                checks[p] = digest(p, True)
            require(checks[p] == h, f"Input changed {f}")
        records[key] = v
    tables = {}
    for key, name in CSV.items():
        f = audit(key).with_suffix(".csv")
        require(digest(f, True) == records[key]["local_sha256"][name], "Frozen public table")
        tables[key] = rows(f)
    v = records["response"]
    require(v["panel_eligible"] and not v["actual_estimates"], "Simulation")
    fp = v["policy_sha256"]
    matches = [records[k]["policy"] for k in ["signs", "sign_history", "recover_pair", "account"]]
    matches.extend([records["branch"]["frozen"], records["clock"]["reference_policy"]])
    matches.extend(r["policy"] for r in records["domains"]["parts"].values())
    require(all(s == fp for s in matches) and len(fp) == 64, "Policies disagree")
    return records, tables, len(checks)


def panel(tables):
    expected = {"response": 3174, "signs": 112, "branch": 248, "account": 184}
    require({k: len(t) for k, t in tables.items()} == expected, "Table size")
    forecasts = {}
    for target in ("demand", "cost"):
        sub = [r for r in tables["response"] if r["panel"] == "fresh_" + target]
        tree = [r for r in tables["branch"] if r["target"] == target]
        signals = {}
        for key in METRICS:
            raw = sorted([r for r in sub if r["variable"] == key], key=lambda r: int(r["h"]))
            exact = sorted([r for r in tree if r["variable"] == key], key=lambda r: int(r["h"]))
            require(
                [int(r["h"]) for r in raw] == list(range(69))
                and [int(r["h"]) for r in exact] == list(range(4)),
                "Horizons",
            )
            block = []
            for h, r in enumerate(raw):
                require(
                    r["eligible"] == "True" and int(r["groups"]) == 16 and int(r["pairs"]) == 128,
                    "Eligibility",
                )
                p, n, b, d, se = [float(r[k]) for k in ("M_plus", "M_minus", "M_base", "response", "mc_se")]
                close(b, (p + n) * 0.5, 1.0e-13)
                close(d, p - b, 1.0e-13)
                require(isfinite(se) and se >= 0, "MCSE")
                pct = float(r["percent_of_base"]) if r["percent_of_base"] else None
                if pct is not None:
                    close(pct, 100 * d / b, 1e-11)
                if key == "I":
                    require(not any([p, n, b, d, se]), "I is no longer zero")
                e = None
                if h < 4:
                    t = exact[h]
                    e = float(t["response"])
                    close(e, (float(t["plus"]) - float(t["minus"])) / 2.0, 1e-13)
                    if h == 0:
                        close(e, d, 1e-13)
                block.append([d, pct, se, b, e])
            signals[key] = block
        for h in range(69):

            def val(k, values=signals, index=h):
                return values[k][index][0]

            close(val("F") - val("P"), val("basis"), 1e-13)
            close(val("expected_spot") - val("F"), val("premium"), 1e-13)
            close(val("Q"), val("flexible") + val("committed"), 1e-13)
            if h:
                close(val("committed"), signals["C"][h - 1][0], 1e-13)
            if h < 3:
                close(val("K_e"), 0.0, 1e-13)
        forecasts[target] = signals
    return forecasts


def sub(z, fields):
    return {k: z[k] for k in fields.split()}


def compact(r, t):
    fresh = r["domains"]["parts"]
    rank = next(
        x
        for x in r["span"]["cases"]
        if (x["case"], x["operator"], x["panel"]) == ("reference", "fixed", "PQBM")
    )
    data = {
        "panels": panel(t),
        "account": [
            [
                z["target"],
                int(z["h"]),
                z["identity"],
                z["term"],
                float(z["level_change"]),
                float(z["normalized_pct"]) if z["normalized_pct"] else None,
                float(z["change_total"]),
                float(z["total_pct"]) if z["total_pct"] else None,
            ]
            for z in t["account"]
        ],
        "csv": {k: audit(k).with_suffix(".csv").read_text(encoding="utf-8") for k in CSV},
        "hash": r["response"]["policy_sha256"],
        "primarySeed": r["signs"]["seed"],
        "signs": [sub(v, "design lag_cap cost demand joint se_joint") for v in r["signs"]["primary"]],
        "clock": [
            sub(v, "variant horizon cost demand joint se_joint no_signal_demand no_signal_cost last_Q")
            for v in r["clock"]["primary"]
        ],
        "param": [
            sub(v, "method n mae_rho mae_sigma_relative on_edge both_near mc_se_near")
            for v in r["recover_pair"]["statistics"]
            if v["sample"] == "fresh_iid" and v["generator"] == "nonlinear"
        ],
        "caps": r["material"]["examples"],
        "market": sub(r["joint_market"], "examples summary reference_grid calendar"),
        "rates": sub(
            r["rates"],
            "examples boundary_examples synthetic_annual_rate_pct unique_reference_dates monthly_cells",
        ),
        "act": r["joint_input"]["aggregates"][0],
        "cost": sub(r["cost"], "levels missing_nbs missing_sc"),
        "inputs": r["anju"]["design_units_per_t"],
        "capacity": sum(x["programs"] for x in r["capacity"]["simultaneous"].values()),
        "fitCount": sum(x["exact"] for x in r["capacity"]["simultaneous"].values()),
        "ore": r["cost"]["adjacent"]["ore_fraction_absolute_component_changes"],
        "qFloors": r["clock"]["versions"][:3],
        "basisChecks": r["carry"]["band_clean"]["discounts"]["unit"]["incompatible_under_both"],
        "support": {k: sub(v["fixed"], "n outside_box") for k, v in r["support"]["channels"].items()},
        "span": sub(rank, "n rank restrictions rms"),
        "grid": r["span"]["ranges"]["all_measurement_scenarios"],
        "audit": [],
        "files": [],
    }
    require(data["act"]["period"] == "post_q3" and data["act"]["weight"] == "equal_month", "Project window")
    require(len(data["clock"]) == 40 and len(data["param"]) == 8 and len(data["signs"]) == 56, "Design")
    require(
        len(data["market"]["reference_grid"]) == 12 and len(data["rates"]["examples"]) == 20, "Price series"
    )

    def roll(name, items):
        data["audit"].append(
            {
                "name": name,
                "visited": sum(z["visited"] for z in items),
                "failures": sum(z["failures"] for z in items),
                "maximum": max(z["max_raw"] for z in items),
            }
        )

    roll("S7 · 原随机样本", list(r["sample"]["parts"].values()))
    roll("R7C · 相同随机样本", [fresh[k] for k in ("iid", "demand", "cost")])
    roll("R7C · 独立随机样本", [fresh["fresh_" + k] for k in ("iid", "demand", "cost")])
    roll("R7C · 方向识别样本", [r["sign_history"]])
    tree = r["branch"]
    data["audit"].append(
        {
            "name": "R7C · 第 0–3 期全树",
            "visited": sum(q["audited_parents"] for q in tree["checks"]),
            "failures": tree["failed"],
            "maximum": max(q["maximum"] for q in tree["checks"]),
        }
    )
    roll("R7C · 持续同号压力", [fresh["corners"]])
    data["corner"] = sub(fresh["corners"], "earliest_h failed_histories trajectories by_worst")
    for k, n in zip(KEYS, NAMES, strict=True):
        f = audit(k)
        data["files"].append(
            {
                "id": k,
                "name": n,
                "file": f.relative_to(ROOT).as_posix(),
                "hash": digest(f, True),
                "csv": k in CSV,
            }
        )
    return data


def render(data):
    txt = TEMPLATE.read_text(encoding="utf-8")
    require(txt.count("@@DATA@@") == 1 and "<script src" not in txt, "Local template")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = txt.replace("@@DATA@@", payload)
    require("@@DATA@@" not in html and "<!doctype html>" in html.lower(), "Invalid template")
    return html.encode("utf-8")


def build(out=None):
    records, tables, count = checked()
    data = compact(records, tables)
    content = render(data)
    summary = {
        "sha256_lf": fingerprints(FILES),
        "audits": len(records),
        "upstream_digests": count,
        "series": len(METRICS),
        "shock_panels": 2,
        "months": 69,
        "records": {k: len(v) for k, v in tables.items()},
        "policy_sha256": data["hash"],
        "html_sha256": hashlib.sha256(content).hexdigest(),
        "scope": "Offline view of synthetic responses, limits, conditional market diagnostics and release windows. Published summaries only. No empirical estimates or hidden local dependencies.",
        "new_model_results": False,
        "changed_equations": False,
    }
    if out is None:
        old = read(audit("overview"))
        check_hashes(old, FILES)
        require(old == {**summary, "local_sha256": old["local_sha256"]}, "Re-render mismatch")
        return old
    dest = private_directory(out)
    with (dest / OUTPUT).open("xb") as f:
        f.write(content)
    return finish(dest, summary, {"输入证据.csv": data["files"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    print(build(args.out)["html_sha256"])
