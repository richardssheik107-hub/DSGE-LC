"""Reconcile investment vintages and separate accounting dates from physical milestones."""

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
    fingerprints,
    finish,
    private_directory,
    read,
    require,
)

REG = ROOT / "references/lc_evidence_yongxing_20261216.json"
SOURCES = read(REG)["sources"]
FILES = [Path(__file__).resolve(), REG, ROOT / "references/lc_phase1_sources_20261216.csv"]
TARGET = 20000
CIP_PAGES = {"YX_H121": 105, "YX_AR21": 156, "YX_H122": 105, "YX_AR22": 154}


def compact(v):
    return re.sub(r"\s+", "", v or "")


def cash(v):
    return int(Decimal((v or "0").replace(",", "")) * 100)


def cip_row(source, tables):
    # Text can be split both vertically across PDF lines and across neighboring cells.
    hits = []
    for table in tables:
        for i, r in enumerate(table):
            if len(r) != 13 or not compact(r[1]).startswith(("496,610", "576,610")):
                continue
            block = table[i : i + (3 if source == "YX_AR21" else 1)]
            row = ["".join(compact(line[col]) for line in block) for col in range(13)]
            require("二期" in row[0] or "碳酸锂" in row[0], "Nameplate match")
            hits.append(row)
    require(len(hits) == 1, "Missing or duplicate CIP row: " + source)
    row = hits[0]
    require(not row[5], "Other movements require review")
    values = [cash(v) for v in row[1:7]]
    budget, opening, add, transfer, other, ending = values
    require(opening + add - transfer - other == ending, "CIP does not close")
    fraction = float(row[7].rstrip("%"))
    calc = 100 * (opening + add) / budget
    return {
        "source": source,
        "page": CIP_PAGES[source],
        "issued": SOURCES[source]["published"],
        "budget_fen": budget,
        "opening_fen": opening,
        "additions_ytd_fen": add,
        "transfer_ytd_fen": transfer,
        "closing_fen": ending,
        "reported_pct": fraction,
        "mechanical_pct": round(calc, 6),
        "printed_not_explained_by_rounding": abs(fraction - calc) > 0.005001,
        "engineering_progress_pct": float(row[8].rstrip("%")),
    }


def verify_originals(home, sources):
    import pdfplumber
    from bs4 import BeautifulSoup

    records = {}
    catalogue = []
    components = None
    for key, r in SOURCES.items():
        folder = home / "来源原件" if r["origin"] == "prior" else sources
        html = key == "YX_PROFILE"
        path = folder / (key + (".html" if html else ".pdf"))
        require(digest(path) == r["sha256"], "Changed source " + key)
        found = {}
        if html:
            found["0"] = compact(BeautifulSoup(path.read_bytes(), "html.parser").get_text())
        else:
            with pdfplumber.open(path) as f:
                for p in r["page_markers"]:
                    current = f.pages[int(p) - 1]
                    found[p] = compact(current.extract_text())
                    if int(p) == CIP_PAGES.get(key):
                        records[key] = cip_row(key, current.extract_tables())
                    if key == "YX_PLAN" and p == "28":
                        [t] = [
                            b
                            for b in current.extract_tables()
                            if any("建筑" in compact(v) for row in b for v in row)
                        ]
                        components = {
                            compact(o[1]): cash(compact(o[2])) * 10000
                            for o in t
                            if compact(o[0]) in "123456" and len(compact(o[0])) == 1
                        }
        for p, markers in r["page_markers"].items():
            require(all(t in found[p] for t in markers), f"Page marker {key} {p}")
            catalogue.append(
                {
                    "key": key,
                    "page": p,
                    "title": r["title"],
                    "published": r["published"],
                    "url": r["url"],
                    "sha256": r["sha256"],
                    "checked_terms": len(markers),
                }
            )
    require(
        len(components) == 6 and sum(components.values()) == cash("532160000"), "Investment decomposition"
    )
    return catalogue, records, components


def timings():
    # March 2021 is an event proxy, not line-specific expenditure authorization.
    # R counts months up to the first full weight; a trailing unit weight is mature.
    result = []
    for source, second in (("profile_quarters", range(13, 16)), ("installation_then_trial", range(16, 18))):
        for first in range(10, 13):
            for last in second:
                for slip in [0, 1]:
                    low = 16 - first
                    high = 19 + slip - last
                    result.append(
                        {
                            "second_convention": source,
                            "L1": first,
                            "L2": last,
                            "full_by_month_slack": slip,
                            "first_R_min": low,
                            "second_R_max": high,
                            "common_R_exists": low <= high,
                            "common_R_count": max(0, high - low + 1),
                            "first_R_max": 19 + slip - first,
                            "mean_completion": (first + last) / 2,
                        }
                    )
    return result


def reconcile(records, components):
    h1, y1, h2, y2 = [records[k] for k in CIP_PAGES]
    initial = sum(components.values()) - components["铺底流动资金"]
    require(initial == h1["budget_fen"] == y1["budget_fen"] == h2["budget_fen"], "Check budget bases")
    require(y1["closing_fen"] == h2["opening_fen"] == y2["opening_fen"], "Opening CIP")
    flows = []
    for year, half, end in [(2021, h1, y1), (2022, h2, y2)]:
        for i, x in enumerate((half, end), 1):
            base = 0 if i == 1 else half["additions_ytd_fen"]
            prev = 0 if i == 1 else half["transfer_ytd_fen"]
            amt = x["additions_ytd_fen"] - base
            transfer = x["transfer_ytd_fen"] - prev
            opening = x["opening_fen"] if i == 1 else half["closing_fen"]
            gap = x["closing_fen"] - opening - amt + transfer
            require(gap == (0 if i == 1 else x["opening_fen"] - half["opening_fen"]), "Half-year bridge")
            flows.append(
                {
                    "period": f"{year}H{i}",
                    "source": x["source"],
                    "begin_fen": opening,
                    "additions_fen": amt,
                    "transferred_fen": transfer,
                    "opening_revision_fen": gap,
                    "end_fen": x["closing_fen"],
                }
            )
    alternatives = {
        "fixed_plan": initial,
        "annual_report_budget": y2["budget_fen"],
        "transfer": y2["transfer_ytd_fen"],
    }
    anchored = [
        {
            "concept": k,
            "yuan": v / 100,
            "per_annual_t": v / 100 / TARGET,
            "per_monthly_t": v * 12 / 100 / TARGET,
        }
        for k, v in alternatives.items()
    ]
    return flows, anchored


def compute(home, sources, out):
    directory = private_directory(out)
    catalogue, records, components = verify_originals(home, sources)
    flows, anchored = reconcile(records, components)
    possible = timings()
    info = {}
    for key in ("profile_quarters", "installation_then_trial"):
        for shift in (0, 1):
            cases = [
                r for r in possible if r["second_convention"] == key and r["full_by_month_slack"] == shift
            ]
            info[f"{key}_slack{shift}"] = {
                "date_combinations": len(cases),
                "common_R_possible": sum(v["common_R_exists"] for v in cases),
            }
    facts = [
        ("2021-01-31", "YX_AR20", 196, "董事会通过投资项目，不作为逐线实际开工月。"),
        ("2021-03-24", "YX_IR75", 1, "披露近期举行开工仪式，仅以当月作为项目共同起点情景。"),
        ("2022Q1 / 2022Q2", "YX_PROFILE", 0, "未署日期的公司介绍按季度披露两条线投产。"),
        ("2022-04-26", "YX_AR21", 83, "年报披露时第一条线已投料测试，第二条线安装设备。"),
        ("2022-06-21", "YX_IR0622", 1, "第一条线仍爬坡，第二条线仍在安装。"),
        ("2022-06-30", "YX_IR0722", 2, "半年度末调研中第一条线爬坡，第二条线设备安装。"),
        ("2022-08-09", "YX_IR0822", 3, "均已投料测试，第一条线日产量接近设计产能。"),
        ("2022-10-15", "YX_FIN", 1, "全项目达产披露日，不能反推每条线实际首个满产日。"),
        ("2022-11-04", "YX_IR1022", 1, "回顾项目十月全面达产。"),
    ]
    events = [
        {"event_or_report_date": t, "key": k, "page": p, "issued": SOURCES[k]["published"], "reading": z}
        for t, k, p, z in facts
    ]
    summary = {
        "sha256_lf": fingerprints(FILES),
        "issuer": "永兴材料",
        "annual_new_t": TARGET,
        "public_files": len(SOURCES),
        "new_originals": sum(x["origin"] == "new" for x in SOURCES.values()),
        "verified_pages": len(catalogue),
        "cip": list(records.values()),
        "flows": flows,
        "investment_scales": anchored,
        "components_fen": components,
        "elapsed_march_2021_to_october_2022": 19,
        "conditional_common_ramp": info,
        "period_basis": "If quarter-of-operation dates proxy first useful output, L1=10..12 and L2=13..15. If installation on June 30 implies no useful output yet and testing by August 9 means some output, use L2=16..17 separately.",
        "restriction": "Exploratory conditional dating. If June ramping implies g1<1 and both lines have reached unit productivity by October then 15-L1<R<=19-L2 for a common time to first full weight. One-month relaxation shown separately. Neither equivalence nor identical ramps is imposed.",
        "limitations": "Percent invested and engineering progress are distinct. Opening balance changed by two fen in 2021. No reason inferred for the higher reported 2022 budget. Transfers can be provisional. Investment, payments and first production differ. Nameplate is not observed effective capacity.",
        "industry_parameters_estimated": False,
        "monthly_interpolation": False,
        "transfer_is_marginal_cost": False,
        "local_replay": "python -m scripts.lc_evidence.project_case --home HOME --sources ORIGINALS --out NEW",
    }
    return finish(
        directory,
        summary,
        {
            "原件定位.csv": catalogue,
            "半年工程变动_分.csv": flows,
            "工程原表_分.csv": records.values(),
            "分线与项目时点.csv": events,
            "单位能力金额.csv": anchored,
            "两线爬坡条件.csv": possible,
        },
    )


def verify():
    r = read(audit("project_case"))
    check_hashes(r, FILES)
    for v in r["cip"]:
        require(
            v["opening_fen"] + v["additions_ytd_fen"] - v["transfer_ytd_fen"] == v["closing_fen"], "CIP"
        )
    f, a = reconcile({x["source"]: x for x in r["cip"]}, r["components_fen"])
    require(f == r["flows"] and a == r["investment_scales"], "Inconsistent flows or units")
    require(not r["monthly_interpolation"] and not r["transfer_is_marginal_cost"], "Scope")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("home", "sources", "out"):
        cli.add_argument("--" + name, type=Path)
    args = vars(cli.parse_args())
    require(all(args.values()) or not any(args.values()), "Supply all paths or none")
    report = compute(**args) if args["home"] else verify()
    print(json.dumps({k: report[k] for k in ("conditional_common_ramp", "investment_scales", "flows")}))
