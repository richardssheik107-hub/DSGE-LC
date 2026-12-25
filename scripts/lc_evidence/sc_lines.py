"""Spodumene lines: identify product reallocation, bound matched-month output (#290).

No stochastic policy is changed. The certificate contains company facts and
outward-rounded shares only. License-restricted production levels stay local.
"""
import argparse
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import ceil, isclose
from pathlib import Path
import re
from urllib.parse import urlparse

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, write_json)

REF = ROOT / "references/lc_evidence_sc_lines_20261225.json"
OUT = VERIFY / "lc_evidence_sc_lines_20261225.json"
ROUTES = VERIFY / "lc_evidence_route_scale_20261225.json"
PRIOR = VERIFY / "lc_evidence_plant_actuals_20261223.json"
DEA = VERIFY / "lc_evidence_plant_availability_20261223.json"
FILES = [Path(__file__).resolve(), REF, ROUTES, PRIOR, DEA]
EARLY = months("2024-08", "2025-05")
LATE = months("2025-08", "2026-05")
PLAN = dict(early=EARLY, late=LATE, clocks=["equal_month", "calendar_day"],
            multipliers=[1., 1.10], variable="spodumene carbonate, physical t",
            scope="Meishan both flexible lines, Yongshan converted line only, "
                  "Ganfeng Dazhou carbonate only, Tianqi Zhangjiagang new line only.",
            denominator="Ten-month rise in reported domestic SC output, not Q/u or total output.",
            conditions="Monthly output ceilings are assumptions. Allow full start months. "
                       "Assume common coverage and one-for-one mapping. No claims of representativeness.",
            excluded=["De'a / Dingsheng", "Guocheng", "Yahua", "Chengxin", "Meishan phase II"],
            market_public_precision="upper percentages rounded up to 0.1 pp",
            estimate_parameters=False)


def fetch(directory):
    """Optional retrieval into a *new* directory. Never replace changed documents."""
    import requests

    private_directory(directory)
    for key, record in read(REF)["documents"].items():
        response = requests.get(record["url"], timeout=(10, 35))
        response.raise_for_status()
        require(sha256(response.content).hexdigest() == record["sha256"],
                f"Source changed: {key}. Use the archived version, not an unverified replacement.")
        with (directory / record["file"]).open("xb") as f:
            f.write(response.content)
        info = {k: record[k] for k in ("file", "url", "size", "sha256")}
        info["retrieved"] = datetime.now().astimezone().isoformat()
        write_json(directory / (key + ".json"), info)


def sources(raw):
    """Reopen each cited physical page. The Tianqi table is a manually read image."""
    import pypdfium2 as pdfium
    from pypdf import PdfReader
    from bs4 import BeautifulSoup

    result = []
    for key, r in read(REF)["documents"].items():
        path = raw / r["file"]
        receipt = read(raw / (key + ".json"))
        require(path.stat().st_size == r["size"] and digest(path) == r["sha256"]
                and all(receipt[k] == r[k] for k in ("file", "url", "size", "sha256")), key)
        require(datetime.fromisoformat(receipt["retrieved"]).date() >= date.fromisoformat(r["publication"]),
                "Invalid retrieval date")
        if path.suffix == ".pdf":
            pages = {}
            with pdfium.PdfDocument(path) as pdf:
                for n in r["anchors"]:
                    page = pdf[int(n) - 1]
                    tp = page.get_textpage()
                    try:
                        pages[n] = tp.get_text_bounded()
                    finally:
                        tp.close()
                        page.close()
        else:
            pages = {"0": BeautifulSoup(path.read_text(encoding="utf8"), "html.parser").get_text()}
        if "manual" in r:
            mark = r["manual"]
            block = PdfReader(path).pages[mark["page"] - 1]["/Resources"]["/XObject"][mark["object"]]
            require(sha256(block.get_data()).hexdigest() == mark["sha256_decoded"], "Tianqi image")
        for n, anchors in r["anchors"].items():
            text = re.sub(r"\s+", "", pages[n])
            require(all(a in text for a in anchors), f"Document anchors: {key}/{n}")
            result.append(dict(key=key, page=int(n), sha256=r["sha256"], hits=len(anchors),
                               manual_image=key == "tq" and n == "16"))
    return result


def mix(th):
    """Annual comparison at fixed design weights, not physical feedstock or LCE."""
    k = 2 * th["line_design_lc_tpy"] / th["design_oh_tpy"]
    e = th["round_t"]
    a, b = th["reported"]
    pairs = []
    for row in (a, b):
        q, cap = [row["lc_" + j] + k * row["oh_" + j] for j in ("q", "cap")]
        first = f"{row['year']}-01"
        online = sum(m >= t for m in months(first, f"{row['year']}-12") for t in th["line_months"])
        lc = online * th["line_design_lc_tpy"] / 12
        oh = (24 - online) * th["design_oh_tpy"] / 24
        require(abs(lc - row["lc_cap"]) <= e and abs(oh - row["oh_cap"]) <= e, "Month schedule")
        approx = [100 * (q + i*e*(1+k)) / (cap - i*e*(1+k)) for i in (-1, 1)]
        require(approx[0] <= row["combined_pct"] <= approx[1], "Combined-rate consistency")
        pairs.append(dict(year=row["year"], available_lc_line_months=online, design_lc_t=lc,
                          complement_oh_t=oh, combined_reported_pct=row["combined_pct"],
                          combined_check_pct=approx, reported_lc_q_over_cap=row["lc_q"]/row["lc_cap"]))
    increase = b["lc_q"] - a["lc_q"]
    displaced = (a["oh_q"] - b["oh_q"]) * k
    return dict(periods=pairs, design_weight=k, lc_gain_t=increase, offset_at_design_weight_t=displaced,
                net_at_design_weight_t=increase-displaced, offset_ratio=displaced/increase,
                offset_ratio_range=[(displaced + i*2*k*e)/(increase - i*2*e) for i in (-1, 1)])


def weight(m, clock):
    require(clock in PLAN["clocks"], "Unknown calendar")
    y, n = map(int, m.split("-"))
    return 1/12 if clock == "equal_month" else monthrange(y, n)[1]/(366 if y == 2024 else 365)


def capacity(facts, clock):
    """Hypothetical service without overdrive. Keep Yongshan's published day convention."""
    th, gf, tq = [facts[k] for k in ("th", "gf", "tq")]
    ys = read(PRIOR)["summary"]["yongshan"]
    start = date.fromisoformat(ys["windows"]["2025"]["resume"])
    stop = date.fromisoformat(ys["windows"]["2026H1"]["switch"])
    cases = []
    for month in months("2024-08", "2026-05"):
        y, n = map(int, month.split("-"))
        share = weight(month, clock)
        days = sum(start <= date(y, n, i) < stop for i in range(1, monthrange(y, n)[1]+1))
        r = dict(month=month, clock=clock, base=month in EARLY, follow=month in LATE,
                 first=share*th["line_design_lc_tpy"]*int(month >= th["line_months"][0]),
                 second=share*th["line_design_lc_tpy"]*int(month >= th["line_months"][1]),
                 ys_days=days, ys=days*ys["rate_from_2025_t_per_year"]["LC"]/365,
                 gf_allowance=share*gf["design_lc_tpy"]*int(month in LATE),
                 tq_allowance=share*tq["design_lc_tpy"]*int(month in LATE
                                                           and month >= tq["switch_window"][0]))
        cases.append(r)
    require(sum(t["ys_days"] for t in cases) == (stop-start).days == 219, "Yongshan interval")
    return cases


def bounds(th, table, multiplier):
    """Extremes of (Aug-Dec25 + Jan-May26) minus (Aug-Dec24 + Jan-May25).

    The annual LC quantity for 2025 covers early, omitted and late blocks.
    To maximize, allocate to late, then omitted, then early. Reverse for the minimum.
    """
    def block(start, end):
        return sum(t["first"]+t["second"] for t in table if start <= t["month"] <= end)
    scale = multiplier
    old = scale*block("2024-08", "2024-12")
    a = scale*block("2025-01", "2025-05")
    b = scale*block("2025-06", "2025-07")
    c = scale*block("2025-08", "2025-12")
    d = scale*block("2026-01", "2026-05")
    e = th["round_t"]
    pre, cur = [r["lc_q"] for r in th["reported"]]
    require(old >= pre-e and a+b+c >= cur-e, "Annual observations violate ceiling")
    lo = max(0., cur-e-a-b) - min(a, cur+e) - min(old, pre+e)
    hi = min(c, cur+e) + d - max(0., cur-e-c-b) - (pre-e)
    aug = next(t["second"] for t in table if t["month"] == th["line_months"][1])
    second = sum(t["second"] for t in table if t["month"].startswith("2025"))
    outside = block("2025-01", "2025-12") - aug
    line_lo = max(0., cur-e-scale*(outside+aug-second))
    aug_lo = max(0., cur-e-scale*outside)
    allowances = {k: scale*sum(t[k] for t in table if t["follow"])
                  for k in ("ys", "gf_allowance", "tq_allowance")}
    require(lo <= hi and 0 <= aug_lo <= aug*scale + 1.e-8, "Feasible bounds")
    return dict(clock=table[0]["clock"], multiplier=scale, meishan_change_t=[lo, hi],
                second_2025_min_t=line_lo, second_aug_min_t=aug_lo,
                second_aug_min_over_design=aug_lo/aug, erase_aug_multiplier=(cur-e)/outside,
                other_allowances_t=allowances, selected_upper_t=hi + sum(allowances.values()))


def summary():
    ref = read(REF)
    facts = ref["facts"]
    p = read(ROUTES)["plan"]
    require((p["early"], p["late"], p["routes"][0]) == (EARLY, LATE, "sc"), "Route windows")
    docs = ref["documents"]
    require(all(urlparse(x["url"]).scheme == "https" and datetime.fromisoformat(x["retrieved"]).date()
                >= date.fromisoformat(x["publication"]) for x in docs.values()), "Source metadata")
    cn = facts["cn"]
    require(read(DEA)["plan"]["annual_design_t"]["dea_carbonate"] == cn["dea_initial_lc_tpy"],
            "De'a line definition")
    discrepancy = cn["consolidated_lc_t"] - .005 - cn["rating_all_salt_t"] - cn["rating_round_t"]
    require(discrepancy > 0 and facts["gc"]["formal"] > LATE[-1], "Scope diagnostics")
    tables = [capacity(facts, k) for k in PLAN["clocks"]]
    cases = [bounds(facts["th"], t, m) for t in tables for m in PLAN["multipliers"]]
    return dict(documents=len(docs), pages=sum(len(x["anchors"]) for x in docs.values()),
                annual=mix(facts["th"]), cn_if_nearest_rounding_gap_t=round(discrepancy, 3),
                scenarios=cases), sum(tables, [])


def upper_percent(upper, change):
    require(change > 0, "Domestic increase required")
    return ceil(1000 * upper / change) / 10


def consistent(a, b):
    """Allow a few ulps from Python's version-specific float summation."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(consistent(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(consistent(v, w) for v, w in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, float) and isclose(a, b, abs_tol=1.e-9, rel_tol=1.e-13)
    return type(a) is type(b) and a == b


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and consistent(v["analysis"], summary()[0]), "Scenario reproduction")
    require(len(v["relative"]) == len(v["analysis"]["scenarios"]), "Incomplete comparison")
    for a, b in zip(v["analysis"]["scenarios"], v["relative"], strict=True):
        require((a["clock"], a["multiplier"]) == (b["clock"], b["multiplier"])
                and 0 < b["ms_upper_pct"] <= b["selected_upper_pct"], "Ordering")
    return v


def run(base, night, raw, out):
    from . import route_scale as rs
    require(rs.OUT == ROUTES, "Wrong reference")
    pages = sources(raw)
    analysis, calendar = summary()
    require(len(pages) == analysis["pages"], "Source count")
    v = read(ROUTES)
    check_hashes(v, rs.FILES)
    a, b, _, _ = rs.inputs(base, night)
    gap = b[:, 0] - a[:, 0]
    change = float(gap.sum())
    require(isclose(change / float(a.sum()), v["components"][0][0], abs_tol=1e-12),
            "Mismatch with #288")
    compare = [dict(early=t, late=u, early_sc_t=float(a[i, 0]), late_sc_t=float(b[i, 0]),
                    difference_t=float(gap[i])) for i, (t, u) in enumerate(zip(EARLY, LATE, strict=True))]
    relative = [dict(clock=r["clock"], multiplier=r["multiplier"],
                     ms_upper_pct=upper_percent(r["meishan_change_t"][1], change),
                     selected_upper_pct=upper_percent(r["selected_upper_t"], change))
                for r in analysis["scenarios"]]
    rec = validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, analysis=analysis, relative=relative))
    private_directory(out)
    return finish(out, rec, {"anchors.csv": pages, "calendar.csv": calendar, "pairs.csv": compare})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", type=Path, help="Retrieve the pinned public files into a fresh folder")
    for key in ("base", "night", "raw", "out"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.fetch:
        fetch(args.fetch)
    else:
        require(all([args.base, args.night, args.raw, args.out]), "Use --base --night --raw --out")
        result = run(args.base, args.night, args.raw, args.out)
        if args.publish:
            write_json(OUT, result)
        print(result["relative"])
