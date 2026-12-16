"""Separate Tianqi's Anju construction accounts, completion and ramp dates.

Original environmental inputs, market input coverage and later realized capacity
are distinct. Accounting is exact to the fen. No monthly interpolation.
"""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

from .record import (
    ROOT,
    audit,
    check_hashes,
    digest,
    doc,
    fingerprints,
    finish,
    measurement,
    private_directory,
    read,
    require,
)

INDEX = ROOT / "references/lc_evidence_anju_20261216.json"
CAT = read(INDEX)["files"]
FILES = [
    INDEX,
    Path(__file__).resolve(),
    doc("measurement"),
    audit("cost"),
    ROOT / "docs/06_equation_chain.md",
]
FOUND = {"TQ_EIA", "TQ_AR24"}
COLS = ("budget", "opening", "added", "transfer", "other", "closing")
DESIGN_T = 20000
LATER_T = 23000
PLAN_WAN = {
    "construction": 102068,
    "other_construction": 23129,
    "contingency": 6260,
    "working_capital": 8899,
    "other": 2745,
}
# Source, investment table page, CIP page, index of first amount.
LAYOUT = [
    ("h22", 33, 124, 3),
    ("a22", 46, 180, 1),
    ("h23", 35, 119, 1),
    ("a23", 46, 187, 1),
    ("h24", 39, 139, 1),
    ("TQ_AR24", 49, 203, 1),
]
DATES = [
    ("2018-09-07", "plan", 1, "批准启动", "建设决议，后续曾放缓。"),
    ("2020-05", "plan", 3, "计划投产", "最初预计，未实现。"),
    ("2022-04", "a21", 59, "年报披露", "逐步恢复建设，非实物开工日。"),
    ("2022-07", "h22", 56, "复核投资", "评审土建招标和进度，非实物开工日。"),
    ("2022-10", "a22", 116, "核定预算", "预算口径单列。"),
    ("2023-10-26", "start23", 1, "已竣工并试车", "按当时项目公告的截至日期，另见投资者关系记录。"),
    ("2023-10-27", "a23", 113, "竣工并试车", "年报与项目公告相差一天，保留两说。"),
    ("2023-12-21", "start23", 1, "首袋通过内检", "未给月产量或销售量。"),
    ("2024-04", "q124", 6, "一季报披露", "已有部分客户认证并开始对外销售，首销日期不明。"),
    ("2024H1", "h24", 39, "半年报项目表", "仍处爬产。"),
    ("2024H1", "TQ_AR24", 64, "年报技术说明", "回溯为上半年完成爬坡，下半年维持满产。"),
    ("2024年中", "TQ_AR24", 33, "年报产能说明", "按年报表述记录，非逐月建成能力。"),
    ("2024Q3", "TQ_AR24", 49, "年报投资表", "三季度达产。"),
    ("2024-08", "ir24", 7, "预转固", "会计处理，非首产。"),
    ("2025-03", "TQ_AR24", 130, "年报披露", "已具备年产2.3万吨建成能力，调整时点不明。"),
]


def fen(value):
    n = Decimal(str(value or "0").replace(",", "")) * 100
    require(n == int(n), "CNY scale")
    return int(n)


def decimal_text(x):
    return f"{Decimal(x) / 100:,.2f}"


def clean(s):
    return re.sub(r"\s+", "", s or "")


def read_sources(home, folder):
    from pypdf import PdfReader

    catalog = {k["key"]: k for k in measurement(home, "来源索引.csv") if k["key"] in FOUND}
    files = {}
    texts = {}
    receipts = []
    for k, info in CAT.items():
        if k in FOUND:
            link = catalog[k]
            require(link["sha256"] == info["sha256"] and link["url"] == info["url"], "Earlier source")
            path = home / link["path"]
        else:
            path = folder / (k + ".pdf")
        require(digest(path) == info["sha256"] and path.stat().st_size == info["nbytes"], k)
        files[k] = path
        with path.open("rb") as fh:
            pdf = PdfReader(fh)
            require(len(pdf.pages) == info["pages"], "Page count")
            for number, markers in info["marks"].items():
                index = int(number)
                s = clean(pdf.pages[index - 1].extract_text())
                if markers:
                    for a in markers:
                        require(a in s, f"Check {k} p.{index} marker {a}")
                else:
                    require(k == "audit23" and not s, "Scan exception")
                texts[k, index] = s
                receipts.append(
                    {
                        "source": k,
                        "file": path.name,
                        "title": info["title"],
                        "pdf_page": index,
                        "checks": len(markers),
                        "mode": "text" if markers else "scanned_manual_20261216",
                        "url": info["url"] + "#page=" + str(index),
                        "sha256": info["sha256"],
                    }
                )
    return files, texts, receipts


def input_check(home, texts):
    usage = {z["item"]: z for z in measurement(home, "安居投入.csv")}
    annual = {
        "矿石干重": 154598,
        "浓硫酸": 53600,
        "纯碱": 47000,
        "烧碱": 9600,
        "电": 58000000,
        "天然气": 28290000,
    }
    intensities = {}
    for k, n in annual.items():
        r = usage[k]
        require(
            int(r["annual_product_t"]) == DESIGN_T
            and float(r["annual_qty"]) == n
            and float(r["qty_per_t"]) == n / DESIGN_T
            and r["source"] == "TQ_EIA",
            "Design basis",
        )
        intensities[k] = n / DESIGN_T
    intensities["无水硫酸钠副产品"] = 71362 / DESIGN_T
    position = -1
    for number in PLAN_WAN.values():
        position = texts["plan", 3].index(f"{number:,}", position + 1)
    require(sum(PLAN_WAN.values()) == 143101, "Announcement composition")
    return intensities


def project_row(path, n, start):
    import pdfplumber

    with pdfplumber.open(path, pages=[n]) as pdf:
        values = [
            [clean(col) for col in row]
            for tab in pdf.pages[0].extract_tables()
            for row in tab
            if "安居" in clean(row[0]) and "碳酸锂" in clean(row[0])
        ]
    require(len(values) == 1, "Expected a single project row")
    fields = values[0][start : start + 7]
    require(len(fields) == 7 and fields[-1].endswith("%"), "Column alignment")
    return [fen(x) for x in fields[:6]], fields[6]


def accounts(files, texts):
    ledger = []
    periods = []
    initial = fen("66,158,773.26")
    total = initial
    earlier = 0
    for k, cumulative_page, statement_page, start in LAYOUT:
        vals, share = project_row(files[k], statement_page, start)
        b, old, add, cap, other, end = vals
        require(old + add - cap - other == end and old == initial, "CIP roll-forward")
        cum = total + add
        require(decimal_text(cum) in texts[k, cumulative_page], "Cumulative investment mismatch")
        require(abs(100 * cum / b - float(share[:-1])) < 0.0051, "Budget completion percentage")
        r = dict(zip(COLS, vals, strict=True))
        half = k.startswith("h")
        y = "2024" if k == "TQ_AR24" else "20" + k[1:]
        ledger.append(
            {
                "key": k,
                "period": y + ("H1" if half else "FY"),
                "pdf_table": statement_page,
                "pdf_cumulative": cumulative_page,
                **r,
                "cumulative": cum,
                "printed_budget_share": share,
            }
        )
        require(end + earlier + cap + other == cum, "Net book vs. gross")
        if half:
            first = r
            flow = [old, add, cap, other, end]
        else:
            require(first["opening"] == old, "Calendar opening")
            flow = [
                first["closing"],
                add - first["added"],
                cap - first["transfer"],
                other - first["other"],
                end,
            ]
            total = cum
            earlier += cap + other
            initial = end
        require(flow[0] + flow[1] - flow[2] - flow[3] == flow[4], "Half-year accounting")
        periods.append(
            {
                "period": y + ("H1" if half else "H2"),
                **dict(zip(COLS[1:], flow, strict=True)),
                "basis": "reported" if half else "FY minus H1",
                "negative_net_additions": flow[1] < 0,
                "physical_start_inferred": False,
            }
        )
    # Separate investment disclosure and CIP close. Restrict the difference
    # interpretation to the actual published magnitudes and accounting classes.
    require(sum(z["other"] for z in periods) == 0 and total == earlier and end == 0, "Completion")
    require(
        ledger[3]["transfer"] == fen("57,622,484.72") and ledger[5]["transfer"] == fen("1,011,266,922.19"),
        "Check scanned and published data",
    )
    require(periods[-1]["added"] < 0 and periods[-1]["transfer"] > 0, "Retain conflicting signs")
    return ledger, periods


def stat(ledger, periods, amounts):
    return {
        "distinct_sources": len(CAT),
        "additional_files": len(CAT) - len(FOUND),
        "pdf_pages_reviewed": sum(len(x["marks"]) for x in CAT.values()),
        "text_pages_checked": sum(bool(z) for x in CAT.values() for z in x["marks"].values()),
        "scanned_manual_comparison": ["audit23", 99, "a23", 187],
        "account_unit": "CNY fen (1/100 yuan)",
        "design_t_per_year": DESIGN_T,
        "later_built_t_per_year": LATER_T,
        "design_units_per_t": amounts,
        "composition_wan": PLAN_WAN,
        "scales_fen": {
            "environmental_estimate": fen(115321 * 10000),
            "2018_plan": fen(sum(PLAN_WAN.values()) * 10000),
            "2018_plan_net_of_initial_working_capital": fen(
                (sum(PLAN_WAN.values()) - PLAN_WAN["working_capital"]) * 10000
            ),
            "2022_july": ledger[0]["budget"],
            "2022_october": ledger[1]["budget"],
            "cumulative_transfers": ledger[-1]["cumulative"],
        },
        "accounting": ledger,
        "flows": periods,
        "unresolved": {
            "2022_other_cumulative_basis_FY_p223_fen": fen(345709100),
            "difference_from_FY_p46_fen": fen(345709100) - ledger[1]["cumulative"],
            "2024H2_flow_residual_fen": periods[-1]["added"],
            "net_change_in_2024H2_meaning": "FY minus H1 cross-report difference. No decomposition into transactions, revisions or reversals is available.",
            "testing": "The December announcement records completion by Oct 26. Annual reports state Oct 27. Both give the same reporting month.",
            "ramp": "2024 H1, midyear and Q3 descriptions differ by disclosure. Transfer in August does not reveal monthly production, the time of physical completion, or g.",
            "capacity": "Do not divide the design BOM by the later 23,000 tonnes or identify utilization from product qualification.",
        },
        "date_gaps_months": {
            "approval_to_first_tested_product": 63,
            "july_review_to_october_trial": 15,
            "july_review_to_first_tested_product": 17,
            "october_budget_to_october_trial": 12,
            "october_budget_to_first_tested_product": 14,
            "first_tested_product_to_preliminary_transfer": 8,
        },
        "monthly_ramp_recovered": False,
        "identified_lag": False,
        "plant_purchase_price_observed": False,
        "physical_negative_starts": False,
        "interpretation": "Source reconciliation only. Capital approval, cost recognition, factory commissioning, first internal test, commercial sales and customer acceptance are different events. No allocation to model J, pJ, m, g or depreciation.",
    }


def compute(home, sources, out):
    folder = private_directory(out)
    files, texts, trace = read_sources(home, sources)
    quantities = input_check(home, texts)
    ledger, periods = accounts(files, texts)
    scope = stat(ledger, periods, quantities)
    info = {"sha256_lf": fingerprints(FILES), **scope}
    dates = [
        dict(zip(["period", "key", "pdf_page", "event", "interpretation"], row, strict=True))
        for row in DATES
    ]
    return finish(
        folder,
        info,
        {
            "公告与页码.csv": trace,
            "项目节点.csv": dates,
            "投资与在建工程_分.csv": ledger,
            "半年报表差额_分.csv": periods,
        },
    )


def verify():
    r = read(audit("anju"))
    check_hashes(r, FILES)
    require(
        r["distinct_sources"] == 16
        and r["additional_files"] == 14
        and r["pdf_pages_reviewed"] == r["text_pages_checked"] + 1,
        "Source count",
    )
    require(len(r["flows"]) == len(r["accounting"]) == 6, "Three reporting years")
    c = r["scales_fen"]
    require(
        c["cumulative_transfers"] == sum(x["transfer"] for x in r["flows"]) == fen("1,068,889,406.91"),
        "Transfers vs cumulative",
    )
    require(r["unresolved"]["2024H2_flow_residual_fen"] == fen("-38,966,906.62"), "Retain report conflict")
    for x in [*r["accounting"], *r["flows"]]:
        require(x["opening"] + x["added"] - x["transfer"] - x["other"] == x["closing"], "Accounting")
    require(
        r["design_units_per_t"]["天然气"] == 1414.5 and r["design_units_per_t"]["矿石干重"] == 7.7299,
        "Units",
    )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("home", "sources", "out"):
        cli.add_argument("--" + k, type=Path)
    a = cli.parse_args()
    paths = [a.home, a.sources, a.out]
    require(all(paths) or not any(paths), "Incomplete local arguments")
    result = compute(*paths) if all(paths) else verify()
    print(json.dumps({k: result[k] for k in ("distinct_sources", "pdf_pages_reviewed", "scales_fen")}))
