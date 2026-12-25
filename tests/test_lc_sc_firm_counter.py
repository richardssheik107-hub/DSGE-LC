"""#308. Optional local check uses Poppler; portable tests use the standard library only."""
from copy import deepcopy
from fractions import Fraction as F
from html.parser import HTMLParser
from itertools import product
from math import ceil, floor, isclose
from pathlib import Path
import subprocess
import sys
import unittest

from scripts.lc_evidence import sc_firm_counter as s
from scripts.lc_evidence.record import check_hashes, digest, mapped, read, require, rows


# Month offsets from Jan-2025. Allocate each block to the minimum and maximum
# signed exposure independently. Only cumulative levels share rounding errors.
PERIODS = {"early": range(8, 13), "late": range(13, 18),
           "route": range(8, 18), "shift": range(9, 19)}


def calendar_bounds(name, include_news):
    spans = PERIODS[name]
    weights = dict(old_t=lambda i: int(i+12 in spans), new_t=lambda i: int(i in spans),
                   difference_t=lambda i: int(i in spans)-int(i+12 in spans))
    bounds = {k: [] for k in weights}
    # Units in 1/1000 physical tonne. 2025 H1, 9m, FY, 2026 Q1, H1, April.
    annual = [2624500, 2625500] if include_news else [2550000, 2650000]
    april = [1760450, 1760550] if include_news else [0]
    for h, nine, a, q, total, ap in product([21495, 21505], [849495, 849505], annual,
                                           [3450000, 3550000], [7950000, 8050000], april):
        blocks = [(5, 6, h), (7, 9, nine-h), (10, 12, a-nine), (13, 15, q)]
        if include_news:
            blocks.extend([(16, 16, ap), (17, 18, total-q-ap)])
        else:
            blocks.append((16, 18, total-q))
        for k, weight in weights.items():
            for choose in (min, max):
                bounds[k].append(sum(vol*choose(weight(t) for t in range(b, e+1))
                                     for b, e, vol in blocks))
    return {k: [min(a)/1000, max(a)/1000] for k, a in bounds.items()}


class Plant(unittest.TestCase):
    def test_archive_index(self):
        j, ref = read(s.OUT), read(s.REF)
        check_hashes(j, s.FILES)
        self.assertEqual(j["plan"], s.PLAN)
        self.assertEqual(len(ref["documents"]), j["source_count"])
        self.assertEqual(sum(len(r["anchors"]) for r in ref["documents"].values()),
                         j["physical_pages_and_web"])
        self.assertEqual(len(ref["readings"]), j["fields"])
        self.assertEqual((j["source_count"], j["physical_pages_and_web"], j["fields"]), (14, 25, 25))
        self.assertTrue(all(not m["ok"] for m in ref["not_used"].values()))
        self.assertEqual(set(j["local_sha256"]), {"pages.csv", "windows.csv"})
        for r in ref["readings"].values():
            k, n = r["source"].split(":")
            self.assertIn(n, ref["documents"][k]["anchors"])
            self.assertEqual(r["locator"].count("~"), 1)
        self.assertEqual([k for k, m in ref["documents"].items() if m["publication"] is None], ["hnsite"])

    def test_plant(self):
        j, ref = read(s.OUT), read(s.REF)
        for name, flag in (("with_profile", True), ("only_filings", False)):
            expect = {k: calendar_bounds(k, flag) for k in PERIODS}
            self.assertEqual(j["plant"][name], expect)
            self.assertEqual(s.plant(ref, flag, flag), expect)
        self.assertEqual(j["line"], s.line(ref, read(s.LINES)))
        x = j["line"]
        self.assertEqual(x["jan_implied_target_t"], 1216.5-16.5)
        self.assertEqual(x["actual_change_t"], x["target_change_t"]+x["excess_change_t"])
        self.assertEqual((x["target_change_t"], x["excess_change_t"]), (450, 94))
        self.assertAlmostEqual(x["april_over_target_pct"], 176050/1650)
        self.assertAlmostEqual(x["break_even_operation_days_at_april_daily_rate"], 600000/1760.5)
        self.assertEqual(x["arrivals_minus_mined_concentrate_t"],
                         {"half": [11750, 21850], "nine": [12800, 13000]})
        self.assertEqual(x["first_half_over_half_nameplate_pct"], 80)
        self.assertEqual((x["july_total_salts_t"], x["october_post_retrofit_oh_t"]), (1869, 2127.5))
        for method, month, outside in [("equal_month", F(1, 12), F(16, 12)),
                                       ("calendar_day", F(30, 365), F(365+122, 365))]:
            row = x["april_over_annual_benchmarks"][method]
            self.assertAlmostEqual(row["rate"], 1760.5/float(20000*month))
            self.assertAlmostEqual(row["threshold_290"], float(37350/(26500*outside)))
            self.assertTrue(1 < row["interval"][0] <= row["rate"] <= row["interval"][1] < 1.1)
            self.assertEqual(row["above_290"], method == "calendar_day")
            self.assertEqual(row["below_290"], method == "equal_month")

    def test_no_product_or_timing_substitution(self):
        ref = read(s.REF)
        for field, attribute, value in [("site25", "kind", "salt_output"), ("apr", "kind", "oh_target"),
                                        ("first25", "unit", "10kt"), ("quarter", "value", "0.75")]:
            edit = deepcopy(ref)
            edit["readings"][field][attribute] = value
            with self.assertRaises(ValueError):
                s.plant(edit, True)
        for name in ("site25", "jan", "apr"):
            ref["readings"].pop(name)
        self.assertEqual(s.plant(ref, False, False), read(s.OUT)["plant"]["only_filings"])
        with self.assertRaises(ValueError):
            s.compare([0, 1], [1, 2], [1, 3])

    def test_signs_and_coverage(self):
        panel = read(s.OUT)["comparison"]
        tab = {(r["window"], r["pt"], r["series"]): r for r in panel}
        self.assertEqual(len(panel), 16)
        self.assertEqual(set(tab), set(product(PERIODS, [.12, .5], ["joint", "smelt"])))
        for (window, pt, series), r in tab.items():
            self.assertEqual(r["pairs"], len(PERIODS[window]))
            cols = ["filings_only_pct", "full_site_pct"]
            if window in ("route", "shift"):
                cols.append("partial_pct")
            for k in cols:
                lo, hi = r[k]
                self.assertLess(lo, hi)
                if series == "smelt" and pt == .5 and window in ("route", "shift"):
                    self.assertTrue(lo < 0 < hi)
                elif window in ("route", "early"):
                    self.assertLess(hi, 0)
                else:
                    self.assertGreater(lo, 0)
        self.assertEqual([tab["route", p, "joint"]["sufficient_2026_q1_and_april_pct"]
                          for p in (.12, .50)], [10, 31])
        self.assertEqual([tab["route", p, "joint"]["sufficient_2026_q1_pct"]
                          for p in (.12, .50)], [16, 47])


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.content = []

    def handle_data(self, data):
        self.content.append(data)


def physical_sources(raw, ref):
    # Poppler keeps merged unit cells on different lines than PDFium.
    overrides = {"first25": "氢氧化锂产量21.50销售吨", "nine25": "氢氧化锂产量849.50销售吨",
                 "quarter": "氢氧化锂产量万吨0.35", "half": "锂盐（氢氧化锂）产量0.80不适用1加工及销售万吨",
                 "salts": "锂盐产量万吨1.36"}
    pages = {}
    for k, doc in ref["documents"].items():
        f = raw/doc["name"]
        require(digest(f) == doc["sha256"] and f.stat().st_size == doc["size"], k)
        if f.suffix == ".pdf":
            text = subprocess.check_output(["pdftotext", "-layout", "-l", str(max(map(int, doc["anchors"]))),
                                            "-enc", "UTF-8", str(f), "-"]).decode("utf8").split("\f")
            for n in doc["anchors"]:
                pages[k+":"+n] = "".join(text[int(n)-1].split())
        else:
            parser = Text()
            parser.feed(f.read_text(encoding="utf8"))
            parser.close()
            pages[k+":0"] = "".join("".join(parser.content).split())
    for k, r in ref["readings"].items():
        pattern = overrides.get(k, r["locator"].replace("~", r["value"]))
        require(pattern in pages[r["source"]] and r["value"] in pattern, k)
    require("相关产销量数据不具备可比性" in pages["h26h:14"], "Trial-period warning")
    require("项目于6月30日正式投产" in pages["hncarbon:0"], "Flexible line date")
    for k, row in ref["not_used"].items():
        receipt = read(raw/(k+".json"))
        require(all(receipt[col] == v for col, v in row.items()) and not receipt["name"], k)
    return set(pages)


def survey(day, j, private):
    base = day/"转产A/核验"
    paths = read(s.SWITCH)["local_sha256"]
    bars = mapped([r for r in rows(base/"bars.csv", paths["bars.csv"]) if r["issue"] == "EA20261128"],
                  "month")
    bal = rows(day/"精矿A/核验B/monthly.csv", read(s.FEED)["local_sha256"]["monthly.csv"])
    qty = {r["month"]: F(r["hydroxide_supply"]) for r in bal}
    require(digest(base/"checks.csv") == paths["checks.csv"] and len(qty) == 25, "Private inputs")
    values = {(r["window"], float(r["pt"]), r["series"]): r for r in private}
    require(len(values) == len(private) == len(j["comparison"]) == 16, "Private windows")
    for r in j["comparison"]:
        name, mode, pt = r["window"], r["series"], F(str(r["pt"]))
        numbers = values[name, r["pt"], mode]

        def span(offset):
            result = [F(0), F(0)]
            for i in PERIODS[name]:
                year, mon = divmod(i+offset-1, 12)
                t = f"{2025+year}-{mon+1:02}"
                a = bars[t]
                for ix, sign in enumerate([-1, 1]):
                    x = F(a["smelt"])+sign*pt*2*F(a["smelt_scale"])
                    if mode == "joint":
                        y = qty[t]-F(a["caustic"])+sign*(F(1, 2)+2*pt*F(a["caustic_scale"]))
                        x = (max if ix == 0 else min)(x, y)
                    result[ix] += x
            return result

        old, new = span(-12), span(0)
        for col, value in zip(("old_low", "old_high", "new_low", "new_high"), old+new, strict=True):
            require(isclose(float(numbers[col]), float(value), abs_tol=1e-7, rel_tol=0), col)
        require(int(numbers["n"]) == len(PERIODS[name]), "Missing month")

        def verify(col, delta):
            corners = [(b-a-F(str(z)))/a for a, b, z in product(old, new, delta)]
            require(r[col] == [floor(min(corners)*1000)/10, ceil(max(corners)*1000)/10], (name, col))

        for flag in [True, False]:
            verify("full_site_pct" if flag else "filings_only_pct", calendar_bounds(name, flag)["difference_t"])
        if name in ("route", "shift"):
            verify("partial_pct", [F(5210450 if name == "route" else 0, 1000)-F(21505, 1000),
                                   F(10678505, 1000)])
        if name == "route":
            for key, qty_t in (("q1", F(3450)), ("q1_and_april", F(521045, 100))):
                enough = next((p for p in range(101)
                               if new[1]-old[0]-qty_t*p/100+F(21505, 1000) < 0), None)
                require(enough == r["sufficient_2026_"+key+"_pct"], key)


def local(day, work):
    j, ref = read(s.OUT), read(s.REF)
    check_hashes(j, s.FILES)
    require(read(work/"核验/audit.json") == j, "Private/public mismatch")
    hits = rows(work/"核验/pages.csv", j["local_sha256"]["pages.csv"])
    require(hits == [{k: str(v) if v is not None else "" for k, v in r.items()}
                     for r in s.archive(work/"raw", ref)], "Pages and receipts")
    require(physical_sources(work/"raw", ref) == set(mapped(hits, "source")), "PDF pages / web")
    survey(day, j, rows(work/"核验/windows.csv", j["local_sha256"]["windows.csv"]))
    print("14 company sources, 25 fields, 16 private comparisons including both coverage tests verified")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
