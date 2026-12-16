"""Separate dated Hunan and Anhui quote checks. Provincial prices never replace the national series."""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from decimal import ROUND_HALF_UP
from decimal import Decimal as D
from pathlib import Path

from mofcom_inputs import ROOT, digest, ensure, read, write_json, write_rows

REG = ROOT / "references/lc_phase1_regional_20261216.json"
META = ROOT / "docs/validation/lc_phase1_regional_20261216.json"
SUB = {"HN": "湖南化工月价核验", "AH": "安徽化工月价核验"}
KIND = {"硫酸": "acid", "纯碱": "ash"}


def shift(month, k):
    y, m = map(int, month.split("-"))
    year, zero_month = divmod(y * 12 + m - 1 + k, 12)
    return f"{year}-{zero_month + 1:02d}"


def pct(x, base):
    return (x / base - 1) * 100


def compact(s):
    return re.sub(r"\s", "", s)


def extract_hn(soup, r):
    month = r["month"]
    ensure(soup.select_one('meta[name="PubDate"]')["content"] == r["issued"], "HN published")
    ensure(compact(soup.select_one('meta[name="ArticleTitle"]')["content"]) == r["title"], "HN title")
    expected = {"硫酸": "98%酸", "纯碱": "工业碱含量≥98.5%"}
    values = []
    quarters = 0
    for table in soup.select("table"):
        if "纯碱" not in table.text:
            continue
        caption = compact(table.find_previous("p").get_text())
        if "季度" in caption:
            quarters += 1
            continue
        ensure(str(int(month[5:])) + "月份" in caption, "wrong table")
        for tr in table.select("tr"):
            cells = [compact(td.get_text()) for td in tr.select("td")]
            if not cells or cells[0] not in KIND:
                continue
            name, grade, unit, *numbers = cells
            ensure(grade == expected[name] and unit == "元/吨", "HN specification")
            now, prior, year, mom, yoy = map(D, numbers)
            for comp, rate in ((prior, mom), (year, yoy)):
                ensure(pct(now, comp).quantize(D(".01"), rounding=ROUND_HALF_UP) == rate, "HN rate")
            for k, price in [(0, now), (-1, prior), (-12, year)]:
                values.append((shift(month, k), KIND[name], grade, price, k, mom if not k else None))
    ensure(len(values) == 6 and {v[1] for v in values} == set(KIND.values()), "HN chemical rows")
    ensure(quarters == int(month == "2023-12"), "quarter-vs-month isolation")
    return values


def extract_ah(soup, r):
    title = compact(soup.select_one("h2.title").get_text())
    text = compact(soup.get_text())
    ensure(title == r["title"] and ("发布时间：" + compact(r["issued"])) in text, "AH release")
    ensure("文章来源：安徽省商务厅" in text, "AH source")
    values = []
    for name, pattern in [("硫酸", r"(?:（98%）|98%)"), ("纯碱", r"工业级(?:，优等品)?")]:
        hits = re.findall(name + r"(" + pattern + r")均价([\d.]+)元/吨，环比(上涨|下降)([\d.]+)%", text)
        if not hits:
            ensure(name not in text and r["month"] == "2024-10", "unparsed chemical")
            continue
        [(grade, price, sign, rate)] = hits
        values.append(
            (
                r["month"],
                KIND[name],
                grade.strip("（）"),
                D(price),
                0,
                D(rate) * (1 if sign == "上涨" else -1),
            )
        )
    ensure(len(values) == (0 if r["month"] == "2024-10" else 2), "AH presence")
    return values


def sources():
    records = read(REG)["files"]
    urls = {
        "HN": "https://fgw.hunan.gov.cn/fgw/jgjc11/",
        "AH": "https://cif.mofcom.gov.cn/newsite/html/anhui/html/392732/",
    }
    ensure(Counter(r["province"] for r in records) == {"HN": 4, "AH": 4}, "scope")
    ensure(len({r["sha256"] for r in records}) == 8, "duplicate record")
    for r in records:
        ensure(r["url"].startswith(urls[r["province"]]) and r["status"] == 200, "institution")
        ensure(re.fullmatch(r"(?:ah|hn)_(?:20\d\d-\d\d|q4_2023)", r["key"]), "file key")
        ensure(re.fullmatch("[a-f0-9]{64}", r["sha256"]) and r["bytes"] > 0, "archive")
        y, m = re.search(r"(\d{4})年(\d{1,2})月", r["title"]).groups()
        ensure(
            y + "-" + m.zfill(2) == r["month"] < datetime.fromisoformat(r["issued"]).strftime("%Y-%m"),
            "period",
        )
    return records


def extracts(home):
    from bs4 import BeautifulSoup

    values = []
    for r in sources():
        file = home / SUB[r["province"]] / "原件" / (r["key"] + ".html")
        ensure(digest(file) == r["sha256"] and file.stat().st_size == r["bytes"], "archive digest")
        soup = BeautifulSoup(file.read_bytes().decode(r["encoding"]), "lxml")
        rows = (extract_hn if r["province"] == "HN" else extract_ah)(soup, r)
        for month, kind, grade, price, k, mom in rows:
            ensure(price > 0, "monthly price")
            values.append(
                {
                    "province": r["province"],
                    "month": month,
                    "item": kind,
                    "grade": grade,
                    "price_cny_t": price,
                    "printed_mom_pct": mom,
                    "offset": k,
                    "source": r["key"],
                    "issued": r["issued"],
                    "url": r["url"],
                }
            )
    return sorted(values, key=lambda v: (v["issued"], v["item"], v["month"]))


def reconcile(values):
    known = {}
    links = []
    overlaps = 0
    for v in values:
        unit = v["province"], v["item"], v["grade"]
        key = (*unit, v["month"])
        if key in known:
            ensure(known[key]["price_cny_t"] == v["price_cny_t"], "conflicting price levels")
            overlaps += 1
        else:
            known[key] = v
        if v["province"] != "AH" or v["offset"]:
            continue
        prev = known.get((*unit, shift(v["month"], -1)))
        if not prev:
            continue
        implied = pct(v["price_cny_t"], prev["price_cny_t"])
        report = v["printed_mom_pct"]
        links.append(
            {
                "province": "AH",
                "month": v["month"],
                "item": v["item"],
                "previous_source": prev["source"],
                "current_source": v["source"],
                "reported_pct": report,
                "arithmetic_pct": implied,
                "sign_conflict": int(implied * report < 0),
                "agrees_at_printed_precision": int(
                    implied.quantize(D(1).scaleb(report.as_tuple().exponent), rounding=ROUND_HALF_UP)
                    == report
                ),
            }
        )
    return list(known.values()), links, overlaps


def provenance():
    files = [Path(__file__).resolve(), REG, Path(__file__).with_name("mofcom_inputs.py")]
    return {f.relative_to(ROOT).as_posix(): digest(f, True) for f in files}


def replay(home, out):
    items = extracts(home)
    panel, links, same = reconcile(items)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "地区月报与引用期.csv", items)
    write_rows(out / "同地区同规格首次可核对记录.csv", panel)
    write_rows(out / "不同月报的环比方向核对.csv", links)
    result = {
        "sha256_lf": provenance(),
        "reports": len(sources()),
        "printed_prices": len(items),
        "repeated_identical_levels": same,
        "quarterly_tables_excluded": 1,
        "within_hunan_pct_checks": 16,
        "months_by_province_and_item": {
            p: {k: sum(v["province"] == p and v["item"] == k for v in panel) for k in KIND.values()}
            for p in SUB
        },
        "selected_reports_without_monthly_chemical_prices": [
            r["key"] for r in sources() if not any(v["source"] == r["key"] for v in panel)
        ],
        "adjacent_anhui_tests": len(links),
        "sign_flags": [
            {k: v[k] for k in ("province", "month", "item", "previous_source", "current_source")}
            for v in links
            if v["sign_conflict"]
        ],
        "interpretation": "Retain both levels and the printed rate separately. Different observations or revisions between reports are possible. Do not infer a corrected vintage.",
        "joined_to_national_panel": False,
        "calibrated": False,
        "local_sha256": {p.name: digest(p) for p in sorted(out.glob("*.csv"))},
    }
    write_json(out / "地区复核.json", result)
    return result


def verify():
    records = sources()
    data = read(META)
    ensure(data["sha256_lf"] == provenance() and data["reports"] == len(records), "input hashes")
    ensure(
        (data["printed_prices"], data["repeated_identical_levels"], data["adjacent_anhui_tests"])
        == (30, 4, 2),
        "source counts",
    )
    ensure(
        data["months_by_province_and_item"] == {"HN": {"acid": 10, "ash": 10}, "AH": {"acid": 3, "ash": 3}},
        "months",
    )
    [item] = data["sign_flags"]
    ensure((item["province"], item["month"], item["item"]) == ("AH", "2025-08", "ash"), "retain discrepancy")
    ensure(data["selected_reports_without_monthly_chemical_prices"] == ["ah_2024-11"], "missing item")
    ensure(not data["joined_to_national_panel"] and not data["calibrated"], "scope")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    expected = verify()
    ensure(bool(args.home) == bool(args.out), "supply --home and --out together")
    if args.home:
        ensure(replay(args.home, args.out) == expected, "different raw replay")
    print(
        json.dumps(
            {
                "source_reports": expected["reports"],
                "direction_flags": len(expected["sign_flags"]),
                "raw_rechecked": bool(args.home),
            }
        )
    )
