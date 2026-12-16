"""Offline panel for HS 283691. Keep licensed observations and API values outside Git."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "references/lc_phase1_trade_extra_20261216.json"
REPORT = ROOT / "docs/validation/lc_phase1_trade_extra_20261216.json"
MONTHS = [f"{2020 + i // 12}-{1 + i % 12:02}" for i in range(69)]
APIBASE = "https://comtradeapi.un.org/public/v1/preview/C/M/HS?period="
RELEASES = {
    "smm_sep.html": ("2025-10-20", "https://news.smm.cn/live/detail/103577809"),
    "mysteel_sep.html": ("2025-10-21", "https://xny.mysteel.com/a/25102115/38E89332F5B02F66.html"),
    "smm_sep2.html": ("2025-10-24", "https://news.smm.cn/news/103587336"),
}
WEBBOOK = "references/trade_inventory_bridge_20261210.json"


def require(ok, k):
    if not ok:
        raise ValueError(k)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check():
    records = json.loads(MANIFEST.read_bytes())
    expected = {
        "partners.json": "https://comtradeapi.un.org/files/v1/app/reference/partnerAreas.json",
        **{k: v[1] for k, v in RELEASES.items()},
    }
    for m in MONTHS:
        p = m.replace("-", "")
        expected[p + ".json"] = (
            APIBASE
            + p
            + "&reporterCode=156&partner2Code=0&customsCode=C00&cmdCode=283691&flowCode=M%2CX&motCode=0&maxRecords=500"
        )
    require(
        {s["file"]: s["url"] for s in records} == expected and len(records) == len(expected),
        "source coverage",
    )
    for s in records:
        require(
            s["http"] == 200
            and s["bytes"] > 0
            and re.fullmatch("[0-9a-f]{64}", s["sha256"])
            and datetime.fromisoformat(s["utc"]).tzinfo,
            s["file"],
        )
        if s["file"][:2] == "20":
            require((0 < s["rows"] < 500 if s["file"][:4] < "2025" else s["rows"] == 0), s["file"])
    return records


def read_api(d, period, n):
    require(not d["error"] and d["count"] == len(d["data"]) == n and n < 500, period)
    out = {}
    for r in d["data"]:
        flow, partner = r["flowCode"], r["partnerCode"]
        require(
            (
                r["period"],
                r["typeCode"],
                r["freqCode"],
                r["reporterCode"],
                r["cmdCode"],
                r["partner2Code"],
                r["customsCode"],
                r["motCode"],
            )
            == (period, "C", "M", 156, "283691", 0, "C00", 0),
            period,
        )
        require(
            flow in ["M", "X"]
            and (flow, partner) not in out
            and r["classificationCode"] in ["H5", "H6"]
            and r["isOriginalClassification"],
            period,
        )
        require(
            r["qtyUnitCode"] == 8
            and r["altQtyUnitCode"] == 8
            and r["netWgt"] is not None
            and r["netWgt"] >= 0
            and r["primaryValue"] is not None
            and r["primaryValue"] >= 0,
            period,
        )
        out[flow, partner] = r
    if n:
        require(all((f, 0) in out for f in ["M", "X"]), period)
    return out


def september(raw):
    from bs4 import BeautifulSoup

    pages = []
    for key, (date, _) in RELEASES.items():
        text = "".join(BeautifulSoup((raw / key).read_text(encoding="utf8"), "html.parser").stripped_strings)
        require(date in text and "2025年9月" in text, key)
        pages.append(text)

    def get(t, s):
        hit = set(re.findall(s, t))
        require(len(hit) == 1, s)
        return Decimal(hit.pop())

    a, b, c = pages
    imp = get(a, r"9月中国进口碳酸锂(\d+)吨")
    exp = get(a, r"9月中国出口碳酸锂(\d+)吨")
    require(
        imp == get(c, r"9月我国碳酸锂进口总量约为(\d+)吨") and exp == get(c, r"9月我国出口碳酸锂(\d+)吨"),
        "SMM versions",
    )
    require(
        abs(imp - get(b, r"2025年9月中国碳酸锂进口数量为([\d.]+)万吨") * 10000) <= 50
        and get(b, r"2025年9月中国碳酸锂出口数量为(\d+)吨") == exp,
        "precision of rounded second source",
    )
    return imp, exp


def book(path):
    import openpyxl

    require(
        sha(path) == json.loads((ROOT / WEBBOOK).read_bytes())["source_workbook_sha256"], "workbook vintage"
    )
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        s = wb["中国碳酸锂进出口数据"]
        require(
            "进口量" in s["F3"].value and "出口量" in s["C3"].value and "净进口" in s["I3"].value, "headers"
        )
        result = {}
        for row in s.iter_rows(min_row=4, max_col=9, values_only=True):
            if isinstance(row[1], datetime) and (m := row[1].strftime("%Y-%m")) in MONTHS:
                require(m not in result, m)
                result[m] = tuple(Decimal(str(row[k])) for k in [5, 2, 8])
        require(sorted(result) == MONTHS[2:-1], "old panel")
        return result
    finally:
        wb.close()


def output(out, fn, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / fn).open("w", encoding="utf-8-sig", newline="") as w:
        c = csv.DictWriter(w, fieldnames=keys, lineterminator="\n")
        c.writeheader()
        c.writerows(rows)
    return sha(out / fn)


def replay(raw, workbook, out):
    sources = check()
    for s in sources:
        require(sha(raw / s["file"]) == s["sha256"], s["file"])
    codes = {r["id"]: r["text"] for r in json.loads((raw / "partners.json").read_bytes())["results"]}
    prev = book(workbook)
    last = september(raw)
    detail = []
    monthly = []
    tests = []
    counts = Counter()
    for month in MONTHS:
        p = month.replace("-", "")
        file = p + ".json"
        n = next(s["rows"] for s in sources if s["file"] == file)
        data = read_api(json.loads((raw / file).read_bytes(), parse_float=Decimal), p, n)
        for (f, c), r in sorted(data.items()):
            detail.append(
                dict(
                    month=month,
                    flow=f,
                    partner=c,
                    partner_name=codes[c],
                    scope="partner" if c else "world",
                    **{
                        k: r[k]
                        for k in (
                            "classificationCode",
                            "netWgt",
                            "isNetWgtEstimated",
                            "qty",
                            "qtyUnitCode",
                            "isQtyEstimated",
                            "altQty",
                            "altQtyUnitCode",
                            "isAltQtyEstimated",
                            "primaryValue",
                            "isReported",
                            "isAggregate",
                        )
                    },
                    file=file,
                )
            )
        row = {"month": month, "un_file": file, "un_status": "available" if n else "empty_response"}
        if month in prev:
            m, x, net = prev[month]
            row.update(book_M_t=m, book_X_t=x, book_net_t=net, book_calc_minus_reported_t=m - x - net)
        if n:
            for i, f in enumerate(["M", "X"]):
                w = data[f, 0]
                partners = [v for (flow, c), v in data.items() if f == flow and c != 0]
                kg = w["netWgt"] - sum(v["netWgt"] for v in partners)
                usd = w["primaryValue"] - sum(v["primaryValue"] for v in partners)
                require(
                    len(partners) > 0 and abs(kg) <= Decimal("0.01") and abs(usd) <= 1, (month, f, kg, usd)
                )
                tests.append(
                    {
                        "month": month,
                        "flow": f,
                        "partners": len(partners),
                        "world_minus_partners_kg": kg,
                        "world_minus_partners_usd": usd,
                    }
                )
                row["un_" + f + "_t"] = w["netWgt"] / Decimal(1000)
                row["un_" + f + "_estimated"] = w["isNetWgtEstimated"]
                if month in prev:
                    diff = row["un_" + f + "_t"] - prev[month][i]
                    row["un_minus_book_" + f + "_t"] = diff
                    counts[f + "_diff_gt_1_t"] += int(abs(diff) > 1)
        if month in prev:
            source = "book_20251016"
        elif n:
            m, x, source = row["un_M_t"], row["un_X_t"], "UN_world"
        else:
            require(month == MONTHS[-1], month)
            m, x = last
            source = "SMM_20251020_rounded_t"
        row.update(
            supplement_M_t=m, supplement_X_t=x, supplement_net_calculated_t=m - x, supplement_source=source
        )
        monthly.append(row)
    out.mkdir(exist_ok=True, parents=True)
    return dict(
        registry_sha256=sha(MANIFEST),
        inputs=[WEBBOOK],
        frequency="monthly",
        scope="China HS 283691, all customs and transport modes. UN netWgt/qty/altQty in kg, primaryValue in USD. M imports, X exports. Never add world to partner rows.",
        observations=len(detail),
        partners_only=sum(r["partner"] != 0 for r in detail),
        distinct_partners=len({r["partner"] for r in detail if r["partner"]}),
        world_estimated=sum(r["isNetWgtEstimated"] for r in detail if r["partner"] == 0),
        partner_estimated=sum(r["isNetWgtEstimated"] for r in detail if r["partner"] != 0),
        partner_sums_checked=len(tests),
        tolerance="0.01 kg and 1 USD for each flow/month. Keep all differences.",
        un_months=[MONTHS[0], MONTHS[59]],
        empty_responses=MONTHS[60:],
        supplemented={r["month"]: r["supplement_source"] for r in monthly if r["month"] not in prev},
        comparison_months=sum("un_minus_book_M_t" in r for r in monthly),
        book_identity_exceptions=[
            r["month"] for r in monthly if abs(r.get("book_calc_minus_reported_t", 0)) > 1e-6
        ],
        **counts,
        caveats=[
            "Estimates remain flagged. Net weights can differ from supplementary quantities. Empty API responses are not zeros.",
            "2025-09: SMM whole tonnes checked against its second article and Mysteel (imports rounded to 100 t, exports to tonnes). Same underlying customs statistics. No claim of a direct customs download.",
            "Auxiliary 69-month comparison with a source flag. No overwrite or inferred domestic consumption. Retain provider values and raw responses locally.",
        ],
        local_sha256={
            fn: output(out, fn, t)
            for fn, t in [
                ("分国别与世界合计.csv", detail),
                ("加总检验.csv", tests),
                ("月度贸易对照.csv", monthly),
            ]
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["raw", "workbook", "out"]:
        parser.add_argument("--" + k, type=Path)
    a = parser.parse_args()
    records = check()
    d = json.loads(REPORT.read_bytes())
    require(
        d["registry_sha256"] == sha(MANIFEST)
        and d["observations"] == sum(r.get("rows", 0) for r in records)
        and d["observations"] == 120 + d["partners_only"]
        and d["partner_sums_checked"] == 120
        and d["empty_responses"] == MONTHS[60:]
        and sorted(d["supplemented"]) == MONTHS[:2] + MONTHS[-1:],
        "invalid public audit",
    )
    if a.raw or a.workbook or a.out:
        require(a.raw and a.workbook and a.out, "supply --raw --workbook --out together")
        require(replay(a.raw, a.workbook, a.out) == d, "local replay failed")
        print("Verified local data and exports")
    else:
        print("Metadata verified only")


if __name__ == "__main__":
    main()
