"""Independent #290 checks: exact per-line allocations, PDF cells and private monthly observations.

python -B -X utf8 -W error -m tests.test_lc_sc_lines --local BASE NIGHT WORK
"""
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
from fractions import Fraction as F
from math import ceil, isclose
from pathlib import Path
import sys
import unittest

from scripts.lc_evidence import sc_lines as sc
from scripts.lc_evidence.record import digest, read, require, rows


def near(x, y):
    require(isclose(float(x), float(y), abs_tol=1.e-8, rel_tol=1.e-12), "Numerical discrepancy")


def days():
    t = date(2024, 8, 1)
    while t < date(2026, 6, 1):
        yield t
        t += timedelta(days=1)


CAL = Counter(d.strftime("%Y-%m") for d in days())
EARLY = [t for t in CAL if t <= "2025-05"]
LATE = [t for t in CAL if t >= "2025-08"]


def service(clock):
    """Build a capacity allocation only from calendar days and published dates."""
    return {t: F(n, 366 if t.startswith("2024") else 365) if clock == "calendar_day" else F(1, 12)
            for t, n in CAL.items()}


def extremum(cells, low, high):
    """Minimize a linear objective on a box with one total interval, exactly.

    For a prescribed total, cheaper slots fill first. All kinks plus both
    endpoints suffice when optimizing over totals. No 2025 block formula used.
    """
    bank = sorted(cells)
    knots = {low, high}
    s = 0
    for _, amount in bank:
        s += amount
        if low <= s <= high:
            knots.add(s)
    require(s >= low, "Infeasible annual total")

    def fill(left):
        cost = 0
        for price, cap in bank:
            take = min(left, cap)
            cost += price * take
            left -= take
        require(left == 0, "Incorrect fill")
        return cost
    return min(fill(x) for x in knots if x <= s)


def independent(clock, multiple):
    w, m = service(clock), F(str(multiple))
    cells = {(t, i+1): 26500*m*r for t, r in w.items()
             for i, start in enumerate(["2024-11", "2025-08"]) if t >= start}

    def objective(cost):
        answer = 0
        for year, low, high in [("2024", 2650, 2750), ("2025", 37350, 37450), ("2026", 0, 53000*m)]:
            slots = [(cost(t, i), c) for (t, i), c in cells.items() if t.startswith(year)]
            answer += extremum(slots, low, high)
        return answer

    def sign(t):
        return int(t in LATE)-int(t in EARLY)
    lo = objective(lambda t, i: sign(t))
    hi = -objective(lambda t, i: -sign(t))
    aug = objective(lambda t, i: int(t == "2025-08" and i == 2))
    year = objective(lambda t, i: int(t.startswith("2025") and i == 2))
    rest = sum(x for (t, i), x in cells.items() if t.startswith("2025") and (t, i) != ("2025-08", 2))
    return dict(meishan_change_t=[lo, hi], second_2025_min_t=year, second_aug_min_t=aug,
                second_aug_min_over_design=aug/(w["2025-08"]*26500), erase_aug_multiplier=37350*m/rest,
                ys=12750*m*F(219, 365), gf_allowance=sum(w[t] for t in LATE)*25000*m,
                tq_allowance=sum(w[t] for t in LATE if t.startswith("2026"))*26000*m)


class Lines(unittest.TestCase):
    def test_scope_and_evidence(self):
        cert = sc.validate(read(sc.OUT))
        registry = read(sc.REF)
        self.assertEqual((cert["plan"]["early"], cert["plan"]["late"]), (EARLY, LATE))
        self.assertEqual(len(registry["documents"]), 22)
        self.assertEqual(sum(len(s["anchors"]) for s in registry["documents"].values()), 36)
        self.assertEqual(len({r["sha256"] for r in registry["documents"].values()}), 22)
        self.assertEqual(set(cert["local_sha256"]), {"pairs.csv", "calendar.csv", "anchors.csv"})
        for value in cert["local_sha256"].values():
            self.assertRegex(value, "^[a-f0-9]{64}$")
        self.assertEqual(registry["facts"]["gc"]["formal"], "2026-07")
        self.assertEqual(cert["analysis"]["cn_if_nearest_rounding_gap_t"], 32.585)
        self.assertEqual(registry["blocked"][0]["status"], 405)
        broken = deepcopy(cert)
        broken["analysis"]["scenarios"][0]["meishan_change_t"][0] = 0
        with self.assertRaises(ValueError):
            sc.validate(broken)

    def test_front_and_product_units(self):
        v = read(sc.OUT)["analysis"]["annual"]
        near(v["lc_gain_t"], 34700)
        near(v["offset_at_design_weight_t"], F(33200*53, 60))
        near(v["net_at_design_weight_t"], F(37400-2700) + F((11300-44500)*53, 60))
        near(v["offset_ratio"], F(332*53, 347*60))
        lo, hi = v["offset_ratio_range"]
        near(lo, F(331*53, 348*60))
        near(hi, F(333*53, 346*60))
        for p, n, lc, pct in zip(v["periods"], (2, 17), (F(27, 44), F(374, 375)), (79.3, 89.3), strict=True):
            near(p["reported_lc_q_over_cap"], lc)
            near(p["combined_reported_pct"], pct)
            near(p["design_lc_t"], F(26500*n, 12))
            near(p["complement_oh_t"], F(30000*(24-n), 12))
            self.assertNotAlmostEqual(float(lc)*100, pct)

    def test_exact_allocations(self):
        cert = read(sc.OUT)
        cases = cert["analysis"]["scenarios"]
        self.assertEqual([(c["clock"], c["multiplier"]) for c in cases],
                         [(k, m) for k in ("equal_month", "calendar_day") for m in (1., 1.1)])
        intervals = []
        for v, record in zip(cases, cert["relative"], strict=True):
            target = independent(v["clock"], v["multiplier"])
            for a, b in zip(v["meishan_change_t"], target.pop("meishan_change_t"), strict=True):
                near(a, b)
            for key, value in target.items():
                near(v[key] if key in v else v["other_allowances_t"][key], value)
            self.assertEqual(v["second_aug_min_t"] == 0, v["multiplier"] == 1.1)
            ms = v["meishan_change_t"][1]
            near(v["selected_upper_t"], ms + sum(target[k] for k in ("ys", "gf_allowance", "tq_allowance")))
            for value, pc in [(ms, record["ms_upper_pct"]), (v["selected_upper_t"], record["selected_upper_pct"])]:
                self.assertGreater(pc, .1)
                near(pc * 10, round(pc * 10))
                intervals.append((100*value/pc, 100*value/(pc-.1)))
        self.assertLess(max(a for a, _ in intervals), min(b for _, b in intervals))


def inspect_cells(raw):
    """Use spatial columns, since the merged utilization field spans both rows."""
    import pdfplumber
    with pdfplumber.open(raw / "th.pdf", pages=[119]) as pdf:
        chars = pdf.pages[0].chars

        def cell(x, y):
            found = sorted((a["x0"], a["text"]) for a in chars if x <= a["x0"] < x+28
                           and abs(a["top"]-y) < 1)
            return "".join(s for _, s in found).strip()
        for x, observed in [(327, ["55.0", "44.5", "4.4", "2.7", "79.3"]),
                            (435, ["17.5", "11.3", "37.5", "37.4", "89.3"])]:
            cells = [cell(x+i, h) for h in (610, 619) for i in (0, 36)]
            require(cells+[cell(x+72, 614.5)] == observed, "Meishan product, capacity or combined rate")
    with pdfplumber.open(raw / "tq.pdf", pages=[16]) as pdf:
        images = [p for p in pdf.pages[0].images if p["srcsize"] == (1206, 887)]
        require(len(images) == 1, "Missing Tianqi raster table")


def local(base, night, work):
    from tests.test_lc_output_scope import reconstruct

    cert = sc.validate(read(sc.OUT))
    out, raw = work / "核验", work / "raw"
    require(read(out / "audit.json") == cert, "Local/public mismatch")
    docs = read(sc.REF)["documents"]
    for key, item in docs.items():
        path = raw / item["file"]
        receipt = read(raw / (key + ".json"))
        require(receipt["url"] == item["url"] and receipt["sha256"] == digest(path) == item["sha256"]
                and path.stat().st_size == item["size"], "Pinned body")
    data = {name: rows(out / name, sha) for name, sha in cert["local_sha256"].items()}
    anchors = {(r["key"], r["page"]): r for r in data["anchors.csv"]}
    require(len(anchors) == len(data["anchors.csv"]) == 36, "Duplicate page")
    for key, item in docs.items():
        for page, texts in item["anchors"].items():
            line = anchors.pop((key, page))
            require(line["sha256"] == item["sha256"] and int(line["hits"]) == len(texts)
                    and line["manual_image"] == str((key, page) == ("tq", "16")), "Scope of evidence")
    require(not anchors, "Extra page")
    inspect_cells(raw)
    slots = Counter(d.strftime("%Y-%m") for d in days() if date(2025, 8, 1) <= d < date(2026, 3, 8))
    calendar = iter(data["calendar.csv"])
    for clock in ("equal_month", "calendar_day"):
        for t, w in service(clock).items():
            r = next(calendar)
            require((r["clock"], r["month"], r["base"], r["follow"]) ==
                    (clock, t, str(t in EARLY), str(t in LATE)), "Calendar")
            near(float(r["first"]), int(t >= "2024-11")*26500*w)
            near(float(r["second"]), int(t >= "2025-08")*26500*w)
            near(float(r["ys"]), F(12750*slots[t], 365))
            near(int(r["ys_days"]), slots[t])
            near(float(r["gf_allowance"]), 25000*w*int(t in LATE))
            near(float(r["tq_allowance"]), 26000*w*int(t >= "2026-01"))
    require(next(calendar, None) is None, "Calendar tail")
    levels, _ = reconstruct(base, night)
    total = 0
    for row, a, b in zip(data["pairs.csv"], EARLY, LATE, strict=True):
        require((row["early"], row["late"]) == (a, b), "Month match")
        x, y = levels[a][1], levels[b][1]
        near(float(row["early_sc_t"]), x)
        near(float(row["late_sc_t"]), y)
        near(float(row["difference_t"]), y-x)
        total += y-x
    for row in cert["relative"]:
        case = independent(row["clock"], row["multiplier"])
        top = case["meishan_change_t"][1]
        near(row["ms_upper_pct"], ceil(1000*top/total)/10)
        all_four = top + sum(case[key] for key in ("gf_allowance", "tq_allowance", "ys"))
        near(row["selected_upper_pct"], ceil(1000*all_four/total)/10)
    print("22 verified documents, 36 page references, paired observations and allocation bounds reproduced.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
