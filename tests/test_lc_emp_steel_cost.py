"""Public consistency checks and offline source replay with exact infeasibility witnesses."""

import argparse
import re
import unittest
from datetime import date, timedelta
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import emp_steel_cost as costs
from scripts.lc_evidence.record import check_hashes, digest, mapped, read, require, rows


def reading(m, s, mp, sp, half=".5"):
    return tuple(dict(cost=D(c), profit=D(p), cost_half=D(half), profit_half=D(half))
                 for c, p in ((m, mp), (s, sp)))


class TestSteelCost(unittest.TestCase):
    def test_archive(self):
        cert = read(costs.OUT)
        check_hashes(cert, costs.FILES)
        self.assertEqual(cert["day_overlap"], 0)
        self.assertEqual(cert["appended_months"], 0)
        self.assertEqual(cert["missing_months"], 7)
        self.assertEqual(cert["evidence"]["articles"], sum(cert["evidence"]["summaries"].values()))
        self.assertEqual(cert["evidence"]["dual_wind_b"], 0)
        self.assertEqual(cert["second"]["cost_articles"], 0)
        for kind in ("current", "earlier"):
            for info in cert[kind].values():
                self.assertEqual(info["strict_positive"]+info["strict_negative"]+info["rounding"], info["n"])
                self.assertLessEqual(info["exact"], info["rounding"])
                for k in ("common_scale", "plus_constant", "separate", "flexible"):
                    self.assertFalse(info[k])
        self.assertEqual(cert["current"]["body"]["rounding"], 1)
        self.assertEqual(cert["current"]["body"]["n"], 7)
        self.assertEqual(cert["earlier"]["panel"]["cost_both"], 711)
        self.assertEqual(cert["earlier"]["panel"]["n"], 709)

    def test_common_price(self):
        x = {1: reading(110, 90, -10, 10), 2: reading(80, 90, 45, 35)}
        a, _ = costs.score(x, "same")
        self.assertEqual(a["exact"], 2)
        self.assertTrue(a["flexible"] and a["common_scale"])
        y = {1: reading(115, 90, -10, 10), 2: reading(85, 90, 45, 35)}
        b, _ = costs.score(y, "offset")
        self.assertFalse(b["common_scale"])
        self.assertTrue(b["plus_constant"] and b["separate"])

    def test_rounding(self):
        a, _ = costs.score({1: reading(103, 100, 1, 2)}, "edge")
        self.assertEqual(a["rounding"], 1)
        self.assertEqual(a["exact"], 0)
        b, _ = costs.score({1: reading(103, 100, 1, 2, ".05")}, "small")
        self.assertEqual(b["rounding"], 0)


def exact_witness(pairs):
    """Find nonnegative row weights. Verify the contradiction using rational arithmetic only."""
    lines = []
    for (m, p, c, v), (s, r, h, w) in pairs:
        # Columns are multiplier on SC cost, two profit multipliers, common offset and RHS.
        lines.append([-s-h, p-v, -r-w, -1, -m+c])
        lines.append([s-h, -p-v, r-w, 1, m+c])
    lines += [[-int(i == j) for i in range(5)] for j in range(3)]
    a = np.asarray(lines, float)
    search = linprog(a[:, 4], A_eq=np.vstack([a[:, :4].T, np.ones(len(a))]),
                     b_eq=[0., 0., 0., 0., 1.], method="highs")
    require(search.success and search.fun < 0, "No contradictory combination")
    active = [lines[i] for i in np.flatnonzero(search.x > 1.e-10)]
    cols = [list(map(F, row[:4]))+[F(1)] for row in active]
    n = len(cols)
    work = [list(r)+[F(int(i == 4))] for i, r in enumerate(zip(*cols, strict=True))]
    for j in range(n):
        k = next(i for i in range(j, len(work)) if work[i][j])
        work[j], work[k] = work[k], work[j]
        work[j] = [w/work[j][j] for w in work[j]]
        for i in range(len(work)):
            if i != j:
                work[i] = [a-work[i][j]*b for a, b in zip(work[i], work[j], strict=True)]
    w = [work[i][-1] for i in range(n)]
    total = [sum(c*F(q) for c, q in zip(w, col, strict=True)) for col in zip(*active, strict=True)]
    require(min(w) >= 0 and total[:4] == [0]*4 and total[4] < 0, "Invalid witness")
    return n


def raw_steel(steel, weekly):
    from lxml import html

    archive = mapped(rows(steel / "研究表/抓取索引.csv"), "来源")
    result = {"锂云母": {}, "锂辉石": {}}
    for r in weekly:
        uri = archive[r["source"]]
        file = steel / uri["本地相对路径"]
        require(digest(file) == r["sha256"] == uri["SHA256"], "Article hash")
        page = html.fromstring(file.read_text(encoding="utf8"))
        body = " ".join(x.text_content() for x in page.xpath('//*[@id="article-content"]/p')).strip()
        ai = page.xpath('//pre[contains(@class,"ai-summary__text")]')[0].text_content()
        field = body if "即期成本" in body else ai
        values = re.findall(r"(-?\d+(?:\.\d+)?)元/吨", field)
        require(len(values) == 2 and list(map(F, values)) == [F(r["cost"]), F(r["profit"])], "Published fields")
        half = [F(1, 2*10**len(x.partition(".")[2])) for x in values]
        t = date(*map(int, re.search(r"(\d+)年(\d+)月(\d+)日", field).groups())).isoformat()
        code = next(k for k in result if k in field)
        require(t == r["day"] and t not in result[code], "Observation date")
        require(("即期成本" in body) == bool(int(r["body"])), "Direct vs summary")
        result[code][t] = [*map(F, values), *half], bool(int(r["body"]))
    m, s = result.values()
    joint = sorted(m.keys() & s.keys())
    require(all(m[t][1] == s[t][1] for t in joint), "No mixed tiers")
    return {k: [(m[t][0], s[t][0]) for t in joint if k == "all" or (k == "body") == m[t][1]]
            for k in ["body", "summary", "all"]}


def raw_smm(folder):
    file = read(costs.source.BOOKS)["books"]["smm"]
    book = folder / file["name"]
    require(digest(book) == file["sha256"], "Workbook hash")
    with ZipFile(book) as handle:
        wb = ET.fromstring(handle.read("xl/workbook.xml"))
        sheet = next(x for x in wb.find("{*}sheets") if x.get("name") == "SMM锂冶炼利润")
        ref = next(v for k, v in sheet.attrib.items() if k.endswith("}id"))
        rels = ET.fromstring(handle.read("xl/_rels/workbook.xml.rels"))
        path = next(r.get("Target") for r in rels if r.get("Id") == ref)
        raw = ET.fromstring(handle.read(path[1:] if path.startswith("/") else "xl/"+path))
    out = {}
    for line in raw.iterfind(".//{*}sheetData/{*}row"):
        r = {c.get("r").rstrip("0123456789"): c.findtext("{*}v", "") for c in line.findall("{*}c")}
        if not re.fullmatch(r"[34]\d{4}(?:\.0+)?", r.get("A", "")) or not all(r.get(k) for k in "BCDE"):
            continue
        d = (date(1899, 12, 30)+timedelta(days=int(F(r["A"])))).isoformat()
        require(d not in out, "Distinct dates")
        out[d] = ([F(r["B"]), F(r["D"]), F(1, 2), F(1, 2)], [F(r["C"]), F(r["E"]), F(1, 2), F(1, 2)])
    return dict(archive=list(out.values()), panel=[p for k, p in out.items() if "2022-11" <= k[:7] <= "2025-09"])


def local(steel, folder, out):
    check = read(costs.OUT)
    check_hashes(check, costs.FILES)
    require(read(out / "audit.json") == check, "Result drift")
    files = {name: rows(out / name, sha) for name, sha in check["local_sha256"].items()}
    for source, sample in [("current", raw_steel(steel, files["quotes.csv"])), ("earlier", raw_smm(folder))]:
        for key, pairs in sample.items():
            cert = check[source][key]
            gaps, remain = [], []
            for (a, b, c, d), (e, f, g, h) in pairs:
                delta = abs((a+b)-(e+f))
                gaps.append(delta)
                remain.append(max(F(0), delta-(c+d+g+h)))
            require(len(pairs) == cert["n"] and gaps.count(0) == cert["exact"] and
                    remain.count(0) == cert["rounding"] and float(median(remain)) == cert["median_remainder"]
                    and float(median(gaps)) == cert["median_abs_gap"], "Independent intervals")
            print(source, key, len(pairs), "exact contradiction rows", exact_witness(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, nargs=3)
    args, rest = parser.parse_known_args()
    if args.local:
        local(*args.local)
    else:
        unittest.main(argv=[__file__, *rest])
