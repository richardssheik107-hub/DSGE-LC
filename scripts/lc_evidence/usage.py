"""Check product-specific physical inputs against issuer and accountant disclosures."""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from .record import (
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
)

CATALOG = ROOT / "references/lc_evidence_inputs_20261216.json"
FILES = [Path(__file__).resolve(), CATALOG, ROOT / "docs/06_equation_chain.md"]
PLAN = read(CATALOG)
PRODUCTS = {"LCO": "钴酸锂产品", "ordinary": "普通三元产品", "high_nickel": "高镍三元产品"}
TYPES = {"LC": "碳酸锂", "LiOH": "氢氧化锂"}


def decode(k):
    part = PLAN[k]
    result = [dict(zip(part["columns"], x, strict=True)) for x in part["rows"]]
    require(len(result) == len({(r["year"], r.get("product", "LFP")) for r in result}), "Duplicated period")
    return result


def matches_display(amount, quantity, stated, parts=1):
    # Inputs are printed to 0.01 t and ratios to 0.0001.
    require(min(amount, quantity) > 0.005 * parts and parts in (1, 2), "Display scale")
    lower = (amount - 0.005) / (quantity + 0.005 * parts)
    upper = (amount + 0.005) / (quantity - 0.005 * parts)
    return lower <= stated + 0.00005 and upper >= stated - 0.00005


def firm_rows():
    items = []
    flows = []
    for r in decode("lfp"):
        total = r["lfp_used"] + r["ncm_used"]
        close(total, r["total_used"])
        close(r["purchased"] + r["converted"], r["added"])
        require(0 <= r["converted"] <= r["wet_purchased"], "Wet tonnes")
        close(100 * r["added"] / total, r["added_over_use_percent"], 0.005)
        usage = r["lfp_used"]
        quantity = r["lfp_output"] + r["lfp_trials"]
        ratio = usage / quantity
        require(
            matches_display(usage, quantity, r["reported_percent"] / 100, 2 if r["lfp_trials"] > 0 else 1),
            "Phosphate ratio",
        )
        items.append(
            {
                "firm": "YN",
                "product": "LFP",
                "year": r["year"],
                "input_type": "LC",
                "output": quantity,
                "input": usage,
                "ratio": ratio,
                "reported_ratio": r["reported_percent"] / 100,
            }
        )
        flows.append(
            {
                "year": r["year"],
                "purchased": r["purchased"],
                "converted": r["converted"],
                "available_addition": r["added"],
                "used": total,
                "addition_less_use": r["added"] - total,
                "added_over_use": r["added"] / total,
                "ratio_without_trials": usage / r["lfp_output"],
                "actual_ratio": ratio,
                "purchase_over_lfp": r["purchased"] / r["lfp_output"],
            }
        )
    for r in decode("cobalt_and_ternary"):
        require(
            (r["input_type"] == "LiOH") == (r["product"] == "high_nickel") and r["input_type"] in TYPES,
            "No LCE substitution",
        )
        value = r["input"] / r["output"]
        require(matches_display(r["input"], r["output"], r["reported_ratio"]), "Reported ratios")
        items.append(
            {
                "firm": "MGL",
                "product": r["product"],
                "year": r["year"],
                "input_type": r["input_type"],
                "output": r["output"],
                "input": r["input"],
                "ratio": value,
                "reported_ratio": r["reported_ratio"],
            }
        )
    return items, flows


def ranges(items):
    groups = defaultdict(list)
    for r in items:
        if r["input_type"] == "LC":
            groups[r["product"]].append(r["ratio"])
    require(
        {k: len(v) for k, v in groups.items()} == {"LFP": 3, "LCO": 4, "ordinary": 4},
        "Avoid repeated filings or salts",
    )
    result = {k: [min(x), max(x)] for k, x in groups.items()}
    result["LMO"] = [PLAN["manganese"][k] for k in ["low", "high"]]
    return result


def extract(folder, key):
    meta = PLAN["files"][key]
    path = folder / (key + ".pdf")
    require(digest(path) == meta["sha256"] and path.stat().st_size == meta["bytes"], "Changed filing")
    a, b = min(meta["pdf"]), max(meta["pdf"])
    text = subprocess.check_output(
        ["pdftotext", "-layout", "-f", str(a), "-l", str(b), "-enc", "UTF-8", str(path), "-"]
    ).decode("utf8")
    pages = [re.sub(r"\s+", "", p) for p in text.split("\f") if p.strip()]
    require(len(pages) == b - a + 1, "Missing text layer")
    return pages


def numbers(group, field, digits=2, percent=False):
    return "".join(format(v[field], f",.{digits}f") + ("%" if percent else "") for v in group)


def in_rows(page, k, terms):
    missing = [n for n, v in enumerate(terms) if v not in page]
    require(not missing, f"Missing table fields: {k} {missing}")


def inspect(folder):
    counts = {}
    for k in PLAN["files"]:
        pages = extract(folder, k)
        if k == "YN_2022":
            rows = decode("lfp")[::-1]
            require([r["year"] for r in rows] == [2021, 2020, 2019], "Year order")
            in_rows(
                pages[0],
                k,
                [
                    "2021年度2020年度2019年度",
                    "采购数①" + numbers(rows, "purchased"),
                    "湿料采购数②" + numbers(rows[:1], "wet_purchased"),
                    "加工成碳酸锂数③" + numbers(rows[:1], "converted"),
                    "④=①+③" + numbers(rows, "added"),
                    "总耗用数⑤" + numbers(rows, "total_used"),
                    "采购耗用比⑥=④/⑤" + numbers(rows, "added_over_use_percent", percent=True),
                    "耗用数①" + numbers(rows, "lfp_used"),
                    "磷酸铁锂产量②" + numbers(rows, "lfp_output"),
                    numbers(rows[:2], "lfp_trials") + "-数量③",
                    "单位耗用比④=①/(②+③)" + numbers(rows, "reported_percent", percent=True),
                ],
            )
            in_rows(pages[1], k, ["耗用数①" + numbers(rows, "ncm_used"), "未形成连续稳定生产"])
            counts[k] = 3
        elif k == "MN_MAR":
            a, b = ranges(firm_rows()[0])["LMO"]
            in_rows(pages[0], k, [f"根据公司经验数据，生产一吨锰酸锂一般消耗{a:.3f}-{b:.3f}吨碳酸锂"])
            counts[k] = 0
        else:
            end = 2022 if k.startswith("CO23") else 2021
            whole = "".join(pages)
            for code, product in PRODUCTS.items():
                group = [
                    r
                    for r in decode("cobalt_and_ternary")
                    if r["product"] == code and end - 2 <= r["year"] <= end
                ][::-1]
                require([r["year"] for r in group] == [end, end - 1, end - 2], "MGL window")
                input_name = TYPES[group[0]["input_type"]]
                in_rows(
                    whole,
                    k,
                    [
                        "".join(str(r["year"]) + "年" for r in group),
                        product + "产量A（吨）" + numbers(group, "output"),
                        input_name + "消耗量B（吨）" + numbers(group, "input"),
                        "C=B/A" + numbers(group, "reported_ratio", 4),
                        "研发耗用和委外加工耗用",
                    ],
                )
            if end == 2022:
                in_rows(whole, k, ["6FV三元材料产品使用三元前驱体及碳酸锂生产", "计算在普通三元材料中"])
            if k == "CO_APR":
                in_rows(whole, k, ["Ni8系、Ni6系", "氢氧化锂单位成本耗用"])
            counts[k] = 9
    return counts


def summary(items, flows, count):
    return {
        "sha256_lf": fingerprints(FILES),
        "files": len(PLAN["files"]),
        "row_appearances": count,
        "physical_product_years": len(items),
        "hydroxide_product_years": sum(r["input_type"] == "LiOH" for r in items),
        "direct_LC_ranges": ranges(items),
        "lc_units": "tonnes of physical LC used / tonne of named output",
        "addition_over_aggregate_use": [f["added_over_use"] for f in flows],
        "difference_without_trial_max": max(f["ratio_without_trials"] - f["actual_ratio"] for f in flows),
        "reported_ratio_max_gap": max(abs(r["ratio"] - r["reported_ratio"]) for r in items),
        "outside_ratio_rounding_only": [
            [r["product"], r["year"]] for r in items if abs(r["ratio"] - r["reported_ratio"]) > 0.00005
        ],
        "precision": "Check overlap of input/output fields independently rounded to 0.01 t and ratio rounded to 0.0001. Use printed quantities, retain both values, do not infer exact unprinted inputs. The sole larger gap is hydroxide and is not included in direct LC ranges.",
        "national_calibration": False,
        "observes_C": False,
        "true_monthly_demand": False,
        "scope": "E05 cross-check. Empirical ranges of named issuer years and one issuer's stated experience only. Hydroxide is a separate route. Purchases, additions, productive use and orders are distinct. Prior small-scale ordinary product of YN is used for reconciliation only. Documents with overlapping observations provide cross-checks, not additional sample size.",
    }


def build(folder=None, out=None):
    items, flows = firm_rows()
    if not folder:
        result = read(audit("usage"))
        check_hashes(result, FILES)
        record = summary(
            items, flows, {"YN_2022": 3, "CO_APR": 9, "CO_MAY": 9, "CO23_A": 9, "CO23_B": 9, "MN_MAR": 0}
        )
        require({**record, "local_sha256": result["local_sha256"]} == result, "Filing summary")
        return result
    counts = inspect(folder)
    files = [
        {
            "id": key,
            "url": v["url"],
            "sha256": v["sha256"],
            "pdf_pages": ";".join(map(str, v["pdf"])),
            "printed": v["printed"],
            "date": v["date"],
            "scope": v["use"],
        }
        for key, v in PLAN["files"].items()
    ]
    return finish(
        private_directory(out),
        summary(items, flows, counts),
        {"分产品单耗.csv": items, "采购与使用口径.csv": flows, "材料索引.csv": files},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "out"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    require(bool(args.sources) == bool(args.out), "Both folders")
    print(json.dumps(build(args.sources, args.out)["direct_LC_ranges"]))
