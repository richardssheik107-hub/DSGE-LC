"""#308: one mine-fed hydroxide line. Ex-post physical accounting only.

Keep survey levels off the public tree. Never replace a reported salt total
with one product, nameplate with output, or a concentrate receipt with use.
"""
import argparse
from datetime import date, datetime
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path
from urllib.parse import urlparse

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

REF = ROOT / "references/lc_evidence_sc_firm_counter_20261225.json"
OUT = VERIFY / REF.name
LINES, SWITCH, FEED = (VERIFY / f"lc_evidence_sc_{k}_20261225.json"
                       for k in ("lines", "switch", "feed"))
FILES = [Path(__file__).resolve(), REF, LINES, SWITCH, FEED]
WINDOWS = {"route": ["2025-08", "2026-05"], "shift": ["2025-09", "2026-06"],
           "early": ["2025-08", "2025-12"], "late": ["2026-01", "2026-05"]}
POINTS = [0.12, 0.5]
PLAN = dict(
    issuer="海南矿业 601969 / 海南星之海新材料有限公司", retrospective=True,
    unit="physical hydroxide tonnes; no LCE conversion or inference of carbonate output",
    windows=WINDOWS, points=POINTS, precision="closed +/- half a printed last place for actuals",
    onset="metallurgical feed trial Feb 2025, qualified output May 2025, flexible line 2026-06-30",
    trial="2026 H1 note on non-comparability. No site growth rate. Coverage may omit trial output.",
    mapping="conditional common physical units, no represented tonne counted twice or weighted above one",
    public_measure="residual smelting change / previous national smelting output, outward to 0.1 pp",
    excluded=["toll share", "ore consumption", "daily operating time", "firm survey membership",
              "fixed market-wide speed ceiling", "conversion coefficients", "parameter fitting"])


def archive(raw, ref):
    """Read the specified physical pages and all field anchors from the original files."""
    import pypdfium2 as pdfium
    from bs4 import BeautifulSoup

    texts, hits = {}, []
    for key, entry in ref["documents"].items():
        f = raw / entry["name"]
        receipt = read(raw / (key + ".json"))
        require(receipt["ok"] and receipt["http"] == 200 and receipt["resolved"] == entry["url"]
                and all(receipt[k] == entry[k] for k in ("name", "size", "url", "sha256", "retrieved"))
                and f.stat().st_size == entry["size"] and digest(f) == entry["sha256"], key)
        day = datetime.fromisoformat(receipt["retrieved"]).date()
        pub = entry["publication"]
        if pub is None:
            require(key == "hnsite", "Only the undated industry profile has no release date")
        else:
            require(date.fromisoformat(pub) <= day, key)
        pages = {}
        if f.suffix == ".pdf":
            require(urlparse(entry["url"]).hostname == "static.cninfo.com.cn"
                    and f"/{pub}/" in entry["url"], key)
            with pdfium.PdfDocument(f) as document:
                for n in entry["anchors"]:
                    page = document[int(n)-1]
                    tp = page.get_textpage()
                    try:
                        pages[n] = tp.get_text_bounded()
                    finally:
                        tp.close()
                        page.close()
        else:
            require(urlparse(entry["url"]).hostname in {"www.hnmining.com", "hnmining.com"}, key)
            html = BeautifulSoup(f.read_text("utf8"), "html.parser")
            pages["0"] = html.get_text().split("THE LATEST NEWS")[0]
            require(not pub or (pub + "发表") in "".join(pages["0"].split()), key)
        for n, anchors in entry["anchors"].items():
            src = f"{key}:{n}"
            text = texts[src] = "".join(pages[n].split())
            require(all(x in text for x in anchors), src)
            hits.append(dict(source=src, publication=pub, sha256=entry["sha256"], anchors=len(anchors)))
    for key, row in ref["readings"].items():
        pattern = row["locator"]
        require(pattern.count("~") == 1 and
                texts[row["source"]].count(pattern.replace("~", row["value"])) == 1, key)
    return hits


def interval(r):
    """Closed conservative reading interval. Nameplates and targets are stated benchmarks."""
    raw = r["value"]
    factor = {"10kt": 10000, "10kt/yr": 10000, "t": 1, "%": 1}[r["unit"]]
    value = F(raw)*factor
    error = F(factor, 2*10**len(raw.partition(".")[2]))
    return value-error, value+error


def point(r):
    a, b = interval(r)
    return (a+b)/2


def line(ref, prior):
    v = ref["readings"]
    x = {k: point(r) for k, r in v.items()}
    design = x["nameplate"]
    require(v["nameplate"]["unit"] == "10kt/yr" and
            all(v[k]["kind"] == "oh_output" for k in ("jan", "apr", "oct")), "Wrong product")
    jan_goal = x["jan"]-x["over"]
    april = x["apr"]
    ratio = 100*april/x["apr_goal"]
    lo, hi = interval(v["peak"])
    require(lo <= ratio <= hi and 0 < jan_goal < x["apr_goal"], "Peak target consistency")
    limits = {s["clock"]: s["erase_aug_multiplier"] for s in prior["analysis"]["scenarios"]
              if s["multiplier"] == 1}
    comparison = {}
    for clock, weight in (("equal_month", F(1, 12)), ("calendar_day", F(30, 365))):
        rate = april/(design*weight)
        bounds = [float(y/(design*weight)) for y in interval(v["apr"])]
        comparison[clock] = dict(rate=float(rate), interval=bounds, threshold_290=limits[clock],
                                 above_290=bounds[0] > limits[clock], below_290=bounds[1] < limits[clock])
    ore = {}
    for term in ("half", "nine"):
        left, right = interval(v["port_"+term]), interval(v["ore_"+term])
        ore[term] = [float(left[0]-right[1]), float(left[1]-right[0])]
    return dict(jan_implied_target_t=float(jan_goal), actual_change_t=float(april-x["jan"]),
                target_change_t=float(x["apr_goal"]-jan_goal),
                excess_change_t=float(april-x["apr_goal"]-x["over"]),
                april_over_target_pct=float(ratio), april_over_annual_benchmarks=comparison,
                break_even_operation_days_at_april_daily_rate=float(30*design/april),
                first_half_over_half_nameplate_pct=float(200*x["half"]/design),
                arrivals_minus_mined_concentrate_t=ore,
                july_total_salts_t=float(x["jul"]), october_post_retrofit_oh_t=float(x["oct"]))


def plant(ref, use_profile, use_april=True):
    """Nonnegative flows, no ceiling, no uniform distribution within reported totals."""
    v = ref["readings"]
    keys = ("first25", "nine25", "annual25", "quarter", "half")
    require(all(v[k]["kind"] == "oh_output" for k in keys), "Wrong output series")
    first, nine, annual, quarter, half = (interval(v[k]) for k in keys)
    a, b = interval(v["site25"]) if use_profile else annual
    require(0 < first[0] < first[1] < nine[0] < nine[1] < annual[0]
            and annual[0] <= a <= b <= annual[1], "2025 cumulative quantities")
    if use_profile:
        require(v["site25"]["kind"] == "oh_output", "Undated profile product")
    apr = interval(v["apr"]) if use_april else (0, 0)
    if use_april:
        require(v["apr"]["kind"] == "oh_output" and interval(v["jan"])[1] < quarter[0],
                "Issuer monthly outputs")
    require(0 < quarter[0] < quarter[1] and quarter[1]+apr[1] < half[0], "2026 cumulatives")
    # Both Aug-Dec and Sep-Dec contain Q4 and are subsets of H2.
    tail = a-nine[1], b-first[0]
    through_may = quarter[0]+apr[0], half[1]
    # The old shift includes 2025 H1 exactly, the old route only Jan-May.
    pieces = {"route": ((0, first[1]), (tail[0]+through_may[0], tail[1]+through_may[1])),
              "shift": (first, (tail[0]+half[0], tail[1]+half[1])),
              "early": ((0, 0), tail), "late": ((0, first[1]), through_may)}
    return {k: dict(old_t=list(map(float, old)), new_t=list(map(float, new)),
                    difference_t=[float(new[0]-old[1]), float(new[1]-old[0])])
            for k, (old, new) in pieces.items()}


def public_range(lo, hi):
    require(lo <= hi, "Inverted range")
    return [floor(1000*lo)/10, ceil(1000*hi)/10]


def compare(old, new, delta):
    """The denominator stays national. Monotonicity uses a positive net new level."""
    require(0 < old[0] <= old[1] and delta[0] <= delta[1] < new[0] <= new[1], "Inconsistent bounds")
    return public_range((new[0]-delta[1])/old[1]-1, (new[1]-delta[0])/old[0]-1)


def market(day, sw, bounds):
    data = rows(day / "转产A/核验/checks.csv", sw["local_sha256"]["checks.csv"])
    require(sw["plan"]["windows"] == WINDOWS and sw["plan"]["points"] == POINTS, "Survey design")
    index = {(float(d["pt"]), d["month"]): d for d in data}
    expected = {(p, m) for p in POINTS for m in months("2024-02", "2026-06")}
    require(set(index) == expected and len(index) == len(data), "Survey dates")
    diagnostics, results = [], []
    filings, refined = bounds["only_filings"], bounds["with_profile"]
    for pt in POINTS:
        for key, span in WINDOWS.items():
            later = months(*span)
            earlier = [str(int(m[:4])-1)+m[4:] for m in later]
            for mode in ("joint", "smelt"):
                old, new = [[sum(float(index[pt, t][mode+"_"+c]) for t in period)
                             for c in ("low", "high")] for period in (earlier, later)]
                full = compare(old, new, refined[key]["difference_t"])
                filing = compare(old, new, filings[key]["difference_t"])
                row = dict(window=key, pt=pt, series=mode, pairs=len(later),
                           full_site_pct=full, filings_only_pct=filing)
                if key in ("route", "shift"):
                    # 2025 trial quantities may be missing on either side. In the
                    # original span retain only Q1 and April 2026 in the lower bound.
                    current = refined["late"]["new_t"][0] if key == "route" else 0.
                    prior = filings[key]["old_t"][1]
                    row["partial_pct"] = compare(old, new, [current-prior, filings[key]["new_t"][1]])
                    if key == "route":
                        # Smallest whole percent sufficient under all corners.
                        for name, qty in (("q1_and_april", current), ("q1", filings["late"]["new_t"][0])):
                            threshold = max(0, floor(100*(new[1]-old[0]+prior)/qty)+1)
                            row["sufficient_2026_"+name+"_pct"] = threshold if threshold <= 100 else None
                diagnostics.append(dict(window=key, pt=pt, series=mode, n=len(later), old_low=old[0],
                                        old_high=old[1], new_low=new[0], new_high=new[1]))
                results.append(row)
    return results, diagnostics


def run(day, raw, out):
    from . import sc_lines, sc_switch

    ref, prior, sw = read(REF), read(LINES), read(SWITCH)
    check_hashes(prior, sc_lines.FILES)
    check_hashes(sw, sc_switch.FILES)
    hits = archive(raw, ref)
    bounds = {"only_filings": plant(ref, False, False), "with_profile": plant(ref, True)}
    results, private = market(day, sw, bounds)
    cert = dict(sha256_lf=fingerprints(FILES), plan=PLAN, source_count=len(ref["documents"]),
                physical_pages_and_web=len(hits), fields=len(ref["readings"]), line=line(ref, prior),
                plant=bounds, comparison=results)
    return finish(private_directory(out), cert, {"pages.csv": hits, "windows.csv": private})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    cert = run(a.day, a.raw, a.out)
    if a.publish:
        write_json(OUT, cert)
    else:
        require(cert == read(OUT), "Recalculation differs from the published audit")
    print(cert["source_count"], cert["physical_pages_and_web"], cert["fields"])
