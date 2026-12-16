"""Replay Sichuan industrial price tables. Regional markets and plant invoices stay distinct."""

import argparse
import re
import subprocess
from datetime import date
from decimal import Decimal as D
from pathlib import Path

from mofcom_inputs import ROOT, digest, ensure, read, write_rows

NAME = "lc_phase1_sichuan_acid_20261216.json"
MANIFEST = ROOT / "references" / NAME
REPORT = ROOT / "docs/validation" / NAME
MONTHS = [f"{2020 + i // 12}-{1 + i % 12:02d}" for i in range(69)]
SPECIAL = {"2023-03": "quarter3"}
FILES = [SPECIAL.get(m, m) for m in MONTHS]


def validate():
    files = read(MANIFEST)
    expected = (
        {m + ".html" for m in FILES}
        | {m + ".pdf" for m in FILES[24:]}
        | {"quarter5.html", "otherJuly.pdf", "otherJuly.html"}
    )
    ensure(len(files) == len(expected) and {r["file"] for r in files} == expected, "file list")
    for r in files:
        section = "rygy" if r["file"].startswith("otherJuly") else "nygy"
        ensure(
            r["url"].startswith("https://fgw.sc.gov.cn/sfgw/" + section + "/")
            and r["http"] == 200
            and re.fullmatch("[0-9a-f]{64}", r["sha256"]),
            r["file"],
        )
    hashes = {r["file"]: r["sha256"] for r in files}
    ensure(hashes["2022-07.pdf"] == hashes["otherJuly.pdf"], "consumer PDF")
    return files


def parse(path, month):
    from bs4 import BeautifulSoup

    s = BeautifulSoup(path.read_text(encoding="utf8"), "html.parser")
    full = "".join(s.stripped_strings).replace(" ", "")
    ensure("四川省能源和工业生产资料价格监测表" in full, month)
    tag = month[:4] + "年" + ("一季度" if month == "2023-03" else "0?" + str(int(month[-2:])) + "月")
    ensure(re.search(tag, full), month)
    pub = date.fromisoformat(s.select_one(".publishedTime").get_text(strip=True)[-10:])
    hit = re.search(r"(?:202\d年)?(\d{1,2})月(\d{1,2})日", full)
    ensure(int(hit[1]) == int(month[5:]), month)
    observed = date.fromisoformat(month + "-" + hit[2])
    ensure(observed <= pub, month)
    lines = [
        ["".join(t.stripped_strings) for t in r.select("td")]
        for r in s.select("tr")
        if r.get_text(strip=True).startswith("硫酸")
    ]
    ensure(len(lines) == 1 and lines[0][:3] == ["硫酸", "98%酸", "元/吨"], month)
    entries = lines[0][3:]
    ensure(len(entries) == ({"2023-03": 6, "2023-05": 1}.get(month, 4)), month)
    v = entries[2] if month == "2023-03" else entries[0]
    ensure(D(v) > 0, month)
    rates = entries[-3:] if len(entries) > 1 else ["", "", ""]
    return {
        "month": month,
        "as_of": str(observed),
        "published": str(pub),
        "release_lag_days": (pub - observed).days,
        "acid98_cny_t": v,
        "printed_mom_pct": rates[0],
        "printed_yoy_pct": rates[1],
        "printed_vs_dec_pct": rates[2],
        "html": path.name,
    }, entries


def check_pdf(path, month, entries):
    if month < "2022-01":
        return "html_only"
    t = subprocess.check_output(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"], stderr=subprocess.DEVNULL
    ).decode()
    if month == "2022-07":
        ensure("城市居民日用工业消费品" in t and "硫酸" not in t, month)
        return "wrong_attachment_excluded"
    if month == "2022-11":
        ensure(not t.strip(), month)
        return "scan_reviewed_visually"
    a = re.search(r"硫酸\s+98%酸\s+元/吨\s+([0-9.]+)([^\r\n]*)", t)
    ensure(a is not None, month)
    values = [a[1]] + a[2].split()[:2] if month == "2023-03" else [a[1]]
    ensure(list(map(D, values)) == list(map(D, entries[: len(values)])), month)
    return "pdf_price_matches"


def audit_changes(rows):
    anomalies = []
    for i, r in enumerate(rows):
        r.update(
            calculated_mom_pct="", mom_status="no_previous", calculated_yoy_pct="", yoy_status="no_previous"
        )
        for k, lag in [("mom", 1), ("yoy", 12)]:
            if i < lag:
                continue
            pct = 100 * (D(r["acid98_cny_t"]) / D(rows[i - lag]["acid98_cny_t"]) - 1)
            printed = r["printed_" + k + "_pct"]
            r["calculated_" + k + "_pct"] = str(pct.quantize(D(".000001")))
            status = (
                "unpublished"
                if printed in ["", "-", "—"]
                else ("match" if abs(D(printed) - pct) <= D("0.011") else "review")
            )
            r[k + "_status"] = status
            if status == "review":
                anomalies.append((r["month"], k))
    return anomalies


def replay(raw, out):
    files = validate()
    for f in files:
        ensure(digest(raw / f["file"]) == f["sha256"], f["file"])
    rows = []
    for month, key in zip(MONTHS, FILES, strict=True):
        r, fields = parse(raw / (key + ".html"), month)
        if month == "2023-03":
            ensure([D(x) for x in fields[:2]] == [D(x["acid98_cny_t"]) for x in rows[-2:]], "Q1 versions")
        if month == "2020-09":
            ensure(fields == parse(raw / "quarter5.html", month)[1], "duplicate monthly listing")
        r["pdf_status"] = check_pdf(raw / (key + ".pdf"), month, fields)
        rows.append(r)
    changes = audit_changes(rows)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "四川98%硫酸逐月核对.csv"
    write_rows(p, rows)
    return {
        "registry_sha256": digest(MANIFEST, True),
        "local_sha256": digest(p),
        "raw_files": len(files),
        "months": len(rows),
        "first": rows[0]["month"],
        "last": rows[-1]["month"],
        "frequency": "monthly",
        "unit": "CNY per metric tonne of 98% sulfuric acid",
        "scope": "Sichuan monitored market averages as of the date displayed. Not a national daily-weighted mean, delivered price or invoice. No VAT or freight assumption.",
        "published_after_month": sum(r["published"][:7] > r["month"] for r in rows),
        "pdf_price_matches": sum(r["pdf_status"] == "pdf_price_matches" for r in rows),
        "review": {k: [m for m, t in changes if t == k] for k in ["mom", "yoy"]},
        "no_printed_change": {
            k: [r["month"] for r in rows if r[k + "_status"] == "unpublished"] for k in ["mom", "yoy"]
        },
        "notes": [
            "Use the issuer HTML for every observation. 2020-09 duplicate HTML and 2023 Q1 January/February levels agree. March appears as a separate column in the quarter table.",
            "2022-07 linked PDF is byte-identical to the consumer goods PDF, excluded. 2022-11 scan compared visually on page 1, hashed on replay.",
            "Preserve missing and conflicting rates, including the 2025-01 break. Threshold 0.011 percentage point for comparing printed rates to changes of displayed levels. Do not splice into the national series.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    d = read(REPORT)
    ensure(
        d["registry_sha256"] == digest(MANIFEST, True) and len(validate()) == d["raw_files"] == 117,
        "register",
    )
    ensure(
        d["months"] == 69 and d["pdf_price_matches"] == 43 and d["review"]["mom"] == ["2025-01"], "vintage"
    )
    ensure(bool(a.raw) == bool(a.out), "--raw DIR --out NEW_DIR")
    if a.raw:
        ensure(d == replay(a.raw, a.out), "local replay")
    print("Sichuan 98% acid:", d["months"], "months, local replay:", bool(a.raw))


if __name__ == "__main__":
    main()
