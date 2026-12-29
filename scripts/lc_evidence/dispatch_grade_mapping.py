"""#799: retrospective grade-share separation on the single #322 calendar."""
import argparse
import hashlib
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

from .record import (ROOT, VERIFY, digest, fingerprints, months, read, require,
                     rows, write_json)

REG = ROOT / "references/lc_evidence_dispatch_grade_mapping_20261229.json"
OUT = VERIFY / REG.name
PANEL = VERIFY / "lc_evidence_emp_inputs_20261225.json"
ROUTES = VERIFY / "lc_evidence_emp_routes_20261225.json"
FILES = [REG, PANEL, ROUTES, Path(__file__).resolve()]
ANCHOR = months("2025-07", "2025-09")
DATES = months("2020-01", "2025-09")
COMMON = months("2023-01", "2025-09")
D = (1, -4, 3)
L1 = sum(map(abs, D))
WIDTHS = (0, .5, 5)
CORNERS = list(product((0, 1), repeat=4))


def stamp(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def signature():
    p = read(REG)
    require(p["id"] == 799 and p["basis"] == [320, 322, 784, 786, 798]
            and p["status"].startswith("Retrospective.") and p["anchor"] == ANCHOR
            and months(*p["levels"]) == DATES and months(*p["overlap"]) == COMMON
            and tuple(p["contrast"]) == D and tuple(p["half_tonnes"]) == WIDTHS
            and read(PANEL)["local_sha256"]["inputs.csv"] == p["panel"]
            and read(ROUTES)["local_sha256"]["routes.csv"] == p["check"], "Frozen design and sources")
    return stamp(fingerprints(FILES))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def partition(row):
    # Original columns are B, T, spodumene, mica, brine. Never perturb the remainder separately.
    _, total, *primary = row
    return (*primary, total - sum(primary))


def limits(row):
    b, total, s, _, _ = row
    require(min(partition(row)) >= 0 and 0 <= b <= total, "Nonnegative margins")
    return max(0, b+s-total), min(b, s)


def residuals(panel, method):
    """Intercept and maximum downward/upward slope in the per-cell half-width."""
    require(len(panel) == 3 and all(len(row) == 5 for row in panel), "Three levels, five columns")
    require(method in ("A", "B"), "Independent editions")
    if method == "A":
        # Dual support of the independent column boxes after eliminating the residual category.
        w = [dot(D, col) for col in zip(*panel, strict=True)]
        for q in CORNERS:
            c = (1, -q[3], *(q[3]-b for b in q[:3]))
            yield dot(c, w), L1*sum(map(abs, c))
    else:
        # Repartition each month. Enumerate attainable endpoints of five projected column errors.
        def error(q, e):
            return e[0] - dot(q, partition(e))
        for q in CORNERS:
            level = sum(d*error(q, row) for d, row in zip(D, panel, strict=True))
            moves = [error(q, e) for e in product((-1, 1), repeat=5)]
            lo = sum(min(d*m for m in moves) for d in D)
            hi = sum(max(d*m for m in moves) for d in D)
            require(lo == -hi and hi > 0, "Attained symmetric extrema")
            yield level, hi


def separation(panel, method):
    corners = list(residuals(panel, method))
    b, *q = [dot(D, col) for col in zip(*[(row[0], *partition(row)) for row in panel], strict=True)]
    lower = b - sum(max(x, 0) for x in q)
    upper = b - sum(min(x, 0) for x in q)
    require(len(corners) == 16 and (lower, upper) == (min(z for z, _ in corners),
            max(z for z, _ in corners)), "All route corners agree with sign support")
    bands = []
    for h in WIDTHS:
        low = min(z-int(h*k) for z, k in corners)
        high = max(z+int(h*k) for z, k in corners)
        require(low >= lower-5*L1*h and high <= upper+5*L1*h, "Conservative sensitivity")
        bands.append([low, high])
    radius = min(Fraction(abs(z), k) for z, k in corners) if lower > 0 or upper < 0 else Fraction(0)
    for h, (lo, hi) in zip(WIDTHS, bands, strict=True):
        require((radius > h) == (lo > 0 or hi < 0), "First touch, including equality")
    return dict(bands=bands, radius=[radius.numerator, radius.denominator], corners=[list(c) for c in corners])


def integer(value):
    number = Fraction(value)
    require(number.denominator == 1, "Whole tonnes as printed")
    return int(number)


def measure(cal, edition):
    reg = read(REG)
    a = rows(cal / ("投入"+edition) / "inputs.csv", reg["panel"])
    b = rows(cal / ("工艺"+edition) / "routes.csv", reg["check"])
    require([r["month"] for r in a] == DATES and [r["month"] for r in b] == months("2023-01", "2026-06"),
            "Unique continuous source calendars")
    match = {r["month"]: [integer(r[k]) for k in ("total_t", "sc_t", "mica_t", "salt_t")] for r in b}
    fields = ("battery_grade", "total", "spodumene", "lepidolite", "brine", "industrial_grade")
    observations = {}
    for rec in a:
        day = rec["month"]
        *row, industrial = [integer(rec["lc_output_"+k+"_t"]) for k in fields]
        require(min(*row, industrial) >= 0, "Nonnegative printed values")
        observations[day] = dict(row=row, industrial=industrial, negative=partition(row)[3] < 0,
                                 conflict=row[0]+industrial != row[1], match=match.get(day) == row[1:])
    checks = []
    for i in range(len(DATES)-2):
        dates = DATES[i:i+3]
        group = [observations[t] for t in dates]
        result = dict(dates=dates, negative=any(r["negative"] for r in group),
                      conflict=any(r["conflict"] for r in group), match=all(r["match"] for r in group))
        if not (result["negative"] or result["conflict"]):
            panel = [r["row"] for r in group]
            result.update(separation(panel, edition))
            industrial = [[r["industrial"], *r["row"][1:]] for r in group]
            other = list(residuals(industrial, edition))
            # Complement only at central values. Its printed errors are not independent of B and T.
            require(all(i[0] == -j[0] for i, j in zip(result["corners"], reversed(other), strict=True)),
                    "Complementary grades and complementary shares at all 16 central corners")
            bounds = [limits(r) for r in panel]
            result["joint_changes"] = [[y[0]-x[1], y[1]-x[0]] for x, y in zip(bounds[:2], bounds[1:], strict=True)]
        checks.append(result)
    require(checks[-1]["dates"] == ANCHOR and checks[-1]["match"] and "bands" in checks[-1],
            "Anchor exact and matched")
    return dict(observations=observations, checks=checks)


def aggregate(archive):
    results = archive["checks"]
    anchor = results[-1]
    exact = [x for x in results if "bands" in x]
    def counts(group):
        return dict(total=len(group), above=[sum(x["bands"][i][0] > 0 for x in group) for i in range(3)],
                    below=[sum(x["bands"][i][1] < 0 for x in group) for i in range(3)])
    return dict(triplets=len(results), negative=sum(x["negative"] for x in results),
                conflict=sum(x["conflict"] for x in results), exact=counts(exact),
                matched=counts([x for x in exact if x["match"]]),
                anchor_lower=[band[0] for band in anchor["bands"]], radius=anchor["radius"],
                ambiguous_steps=sum(a < 0 < b for a, b in anchor["joint_changes"]))


def verify(body):
    core = {k: v for k, v in body.items() if k != "fingerprint"}
    require(set(body) == {"id", "source", "private", "summary", "fingerprint"} and body["id"] == 799
            and body["source"] == signature() and stamp(core) == body["fingerprint"]
            and len(bytes.fromhex(body["private"])) == 32, "Signed results")
    s = body["summary"]
    require(s["triplets"] == len(DATES)-2 and s["ambiguous_steps"] == 2
            and 0 <= max(s["negative"], s["conflict"]) <= s["triplets"]-s["exact"]["total"]
            <= s["negative"]+s["conflict"], "Exact partition coverage")
    x, y = s["exact"], s["matched"]
    require(1 <= y["total"] <= min(len(COMMON)-2, x["total"]), "Common coverage")
    for group in (x, y):
        require(all(0 <= a+b <= group["total"] for a, b in zip(group["above"], group["below"], strict=True)),
                "Disjoint signs")
        for key in ("above", "below"):
            a, b, c = group[key]
            require(0 <= c <= b <= a and (key == "below" or c >= 1), "Nested rejection counts")
            require(all(0 <= p-q <= x["total"]-y["total"] for p, q in zip(x[key], y[key], strict=True)),
                    "Matching subset")
    lo = s["anchor_lower"]
    require(len(lo) == 3 and Fraction(*s["radius"]) > 5
            and all(0 < lo[0]-5*L1*h <= z <= lo[0]-L1*h for z, h in zip(lo, WIDTHS, strict=True)),
            "Anchor retained under wider intervals")
    return body["fingerprint"]


def run(lab, publish=False):
    lab = lab.resolve()
    dest = lab / "grade799"
    require(lab.is_dir() and not lab.is_relative_to(ROOT) and dest.resolve() == dest, "Private output only")
    src = signature()
    cal = lab.parent.parent / "真实校准_20261225"
    a, b = (measure(cal, e) for e in "AB")
    require(a == b and signature() == src, "Two editions, both methods and every corner")
    for e, obj in zip("AB", [a, b], strict=True):
        file = dest / (e+".json")
        require(file.resolve() == file, "Local archive path")
        if not file.exists():
            write_json(file, obj)
        require(read(file) == obj, "Preserve original archive")
    result = dict(id=799, source=src, private=stamp(a), summary=aggregate(a))
    body = dict(result, fingerprint=stamp(result))
    verify(body)
    if publish and not OUT.exists():
        write_json(OUT, body)
    if OUT.exists():
        require(read(OUT) == body, "Unchanged aggregate")
    return body["fingerprint"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--lab", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    require(args.lab or not args.publish, "Private inputs required to publish")
    print("Checked #799", run(args.lab, args.publish) if args.lab else verify(read(OUT)))
