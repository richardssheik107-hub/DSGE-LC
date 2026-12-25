"""Independent XML/Decimal monthly replay for authorized input holders."""

import argparse
import math
import re
import unittest
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts.lc_evidence import emp216_monthly as m
from scripts.lc_evidence.record import ROOT, check_hashes, digest, months, read, require, rows


def near(x, y):
    require(math.isclose(float(x), float(y), abs_tol=1.e-7, rel_tol=1.e-10), "Difference")


class TestArchive(unittest.TestCase):
    def test_public(self):
        a = read(m.OUT)
        check_hashes(a, m.FILES)
        self.assertEqual((len(a["coverage"]), len(a["pairs"]), len(a["local_sha256"])), (19, 17, 5))
        for r in a["pairs"]:
            self.assertTrue(0 <= r["equal_dates"] <= r["common_dates"])
            self.assertTrue(0 < r["usable"] <= r["n"] <= 259)
            self.assertTrue(0 <= r["same_abs_pct"] <= r["max_same_pct"])
        for r in a["against_core"] + a["against_archives"]:
            self.assertEqual(r["n"], sum(r[k] for k in ("overlap", "earlier", "internal", "later")))
            if "common_days" in r:
                self.assertEqual(a["coverage"][r["new"]]["days"], r["only_days"] + r["common_days"])
        self.assertEqual([r["joint"] for r in a["fixed"]], [69, 69, 26, 9])
        self.assertEqual(a["coverage"]["smm_industry"]["zero"], 581)
        self.assertEqual(a["coverage"]["dw_lfp"]["missing"], 6)

    def test_dates_and_calendar(self):
        self.assertEqual(m.stamp("2020-01-10"), "2020-01-10")
        self.assertIsNone(m.stamp("2020年1月均价"))
        d = m.summarize({"X": {"2020-01-01": 1., "2020-03-02": 2.}})
        self.assertEqual(d["X", "2020-01"]["partial"], 1)
        self.assertEqual(d["X", "2020-02"]["thin"], 1)
        self.assertIsNone(d["X", "2020-02"]["mean"])
        self.assertEqual(d["X", "2020-03"]["screen"], 0)

    def test_shared_dates(self):
        x = {"2025-01-01": 50., "2025-01-02": 300.}
        y = {"2025-01-02": 300., "2025-01-03": 450.}
        v = m.summarize({"x": x, "y": y, "z": {"2025-01-05": 1.}})
        a = m.match(v["x", "2025-01"], v["y", "2025-01"])
        self.assertEqual((a["quotes"], a["same_gap"], a["n_shared"]), (0., 0., 1))
        near(a["all_gap"], a["date_new"] + a["date_old"])
        b = m.match(v["x", "2025-01"], v["z", "2025-01"])
        self.assertIsNone(b["quotes"])
        self.assertFalse(b["screen"])


def extract(path, sheet, date_key, mapping):
    series = {key: defaultdict(dict) for key, _ in mapping.values()}
    skipped = []
    with ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = wb.find("{*}sheets")
        index = next(i for i in sheets if sheet is None or i.attrib["name"] == sheet)
        ref = next(v for k, v in index.attrib.items() if k.endswith("}id"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        name = next(x.attrib["Target"] for x in rels if x.attrib["Id"] == ref)
        strings = ["".join(t.text or "" for t in item.iterfind(".//{*}t"))
                   for item in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        page = ET.fromstring(z.read(name[1:] if name.startswith("/") else "xl/" + name))
        for r in page.iterfind(".//{*}sheetData/{*}row"):
            fields = {}
            for c in r.findall("{*}c"):
                col = c.attrib["r"].rstrip("0123456789")
                if col != date_key and col not in mapping:
                    continue
                text = c.findtext("{*}v", "")
                fields[col] = strings[int(text)] if text and c.get("t") == "s" else text
            v = fields.get(date_key) or ""
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                t = date.fromisoformat(v)
            elif re.fullmatch(r"[34]\d{4}(?:\.0+)?", v):
                t = date(1899, 12, 30) + timedelta(days=int(float(v)))
            else:
                continue
            for col, (key, factor) in mapping.items():
                q = fields.get(col)
                if not q:
                    continue
                if q == "#N/A" or Decimal(q) <= 0:
                    skipped.append((key, t.isoformat()))
                    continue
                dest = series[key][t.isoformat()[:7]]
                require(t not in dest, "Repeated day")
                dest[t] = Decimal(q) * factor
    return series, skipped


def local(folder, run, out):
    cert = read(m.OUT)
    require(read(out / "audit.json") == cert, "Public and local audits")
    for name, expected in cert["local_sha256"].items():
        require(digest(out / name) == expected, "Local output")
    config = read(ROOT / "references/lc_evidence_emp216_20261225.json")
    new = next(f["sha256"] for f in config["files"] if f["role"] == "expanded")
    f = next(p for p in (run / "216原件").glob("*.xlsx") if not p.name.startswith("~$") and digest(p) == new)
    table, errors = extract(f, None, "A", {k: (k, 1 if k in "BDGJ" else 10000) for k in "BCDEFGIJRW"})
    for key, book in m.CONFIG["books"].items():
        src = folder / book["name"]
        require(digest(src) == book["sha256"], "Old book")
        first = ("SMM钴锂新能源价格", "B", dict(C="battery", D="industry", E="hydroxide", Q="lfp"))
        cases = [first] if key == "smm" else [
            ("锂", "A", dict(F="battery", E="industry", D="hydroxide")),
            ("正极材料", "A", dict(B="lfp")), ("电解液1 ", "A", dict(G="lipf6"))]
        for title, day, fields in cases:
            vals, exc = extract(src, title, day, {c: (key+"_"+name, 1 if key == "smm" else 10000)
                                                   for c, name in fields.items()})
            table.update(vals)
            errors += exc
    require(sorted(errors) == sorted((x["series"], x["day"]) for x in rows(out / "excluded.csv")),
            "Explicit exclusions")
    grid = rows(out / "monthly.csv")
    require(len(grid) == len(table)*len(months("2005-01", "2026-07")), "All columns and months")
    for r in grid:
        series = table[r["key"]]
        known = series.get(r["month"], {})
        require(len(known) == int(r["n"]), "Observed count")
        require(bool(int(r["partial"])) == (r["month"] in (min(series), max(series))), "Endpoint")
        if known:
            near(sum(known.values())/len(known), r["mean"])
        else:
            require(not r["mean"], "Absent month remains blank")
    diffs = defaultdict(list)
    for r in rows(out / "paired.csv"):
        keys = (r["new"], r["old"])
        x, y = (table[k].get(r["month"], {}) for k in keys)
        dates = set(x).intersection(y)
        require(len(dates) == int(r["n_shared"]), "Matched calendar")
        if dates:
            gap = sum(x[t] for t in dates) / sum(y[t] for t in dates) - 1
            near(gap, r["same_gap"])
            near(float(r["all_gap"]), sum(float(r[k]) for k in ("quotes", "date_new", "date_old")))
            if len(dates) >= 10 and all(r["month"] not in (min(table[k]), max(table[k])) for k in keys):
                diffs[keys].append(abs(gap)*100)
        else:
            require(not r["same_gap"], "No invented matched comparison")
    for r in cert["pairs"]:
        valid = diffs[r["new"], r["old"]]
        near(len(valid), r["usable"])
        near(median(valid), r["same_abs_pct"])
    for r in rows(out / "increments.csv"):
        prior = set().union(*(table[k].get(r["month"], {}) for k in r["old_sources"].split("|")))
        days = set(table[r["column"]].get(r["month"], {}))
        near(len(days - prior), r["new_only"])
    print("Local XML replay matched the calendars, monthly levels, price pairs and exclusions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--local", type=Path, nargs=3)
    opts, other = parser.parse_known_args()
    if opts.local:
        local(*opts.local)
    else:
        unittest.main(argv=["test_lc_emp216_monthly", *other])
