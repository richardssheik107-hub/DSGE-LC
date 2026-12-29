"""#821. Read only the licensed historical #322 levels inside the #319 calendar.

The December archive contains later surveys alongside the original panel.
Never backfill a #322 field with a neighbouring source or mix A and B.
"""
import calendar
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from .record import ROOT, VERIFY, digest, mapped, months, read, require, rows


ARCHIVE = VERIFY / "lc_evidence_survey_review_20261227.json"
CALENDAR = VERIFY / "lc_evidence_emp_calendar_20261225.json"
INPUTS = VERIFY / "lc_evidence_emp_inputs_20261225.json"
CORE = ROOT / "references/core_panel_verification_20261210.json"
NBS = ROOT / "data/public_downloads/nbs_monthly_price_indices.csv"
CHAIN = ROOT / "data/derived/nbs_monthly_chain_2020-01_2026-11.csv"
RECEIPTS = {
    ARCHIVE: "1a3ea5c18362f4dadc45b24744bd8d04965c3d5ab032c5da52c181404b9805c3",
    CALENDAR: "2bec3c6e9e6c2b0897ba2072883780811355e04d12cfc91477b2ae5e65e552c7",
    INPUTS: "138a605d30e7505f93f6e643c893eed7f0579f611f4796a32d0d58b18dd53a5e",
}
FILES = [Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_industry_archive.py",
         *RECEIPTS, CORE, NBS, CHAIN]
DATES = months("2020-01", "2025-09")
CAL_DATES = months("2020-01", "2026-06")
COST = months("2022-11", "2025-09")
SMM = "SMM 2025-10-16"
# Output name, exact #322 field, units, source vintage and construction.
SPEC = {
    "month": ("month", "YYYY-MM", "#322", "natural month"),
    "days": ("days", "days", "#322", "calendar days, including holidays"),
    "cpi": ("cpi", "2020-01=1", "NBS monthly releases", "chain of CPI month-on-month rates"),
    "p": ("lc_spot_cny_t", "CNY/t LC", SMM, "domestic battery grade 99.5%, nominal daily quote mean"),
    "q": ("lc_output_total_t", "t LC", SMM, "published all-grade monthly total"),
    "primary": ("primary_t", "t LC", SMM, "spodumene + lepidolite + brine, #322 analytical q"),
    "sc": ("lc_output_spodumene_t", "t LC", SMM, "monthly spodumene route production"),
    "mica": ("lc_output_lepidolite_t", "t LC", SMM, "monthly lepidolite route production"),
    "salt": ("lc_output_brine_t", "t LC", SMM, "monthly brine route production"),
    "ore": ("sc6_cny_t", "CNY/t concentrate", SMM + " and CFETS",
            "mean of matched daily CIF China SC6 USD quotes times same-day CNY/USD central parity"),
    "lfp": ("lfp_t", "t cathode", SMM, "monthly LFP production, physical tonnes, sheet column M"),
    "install": ("battery_install_gwh", "GWh", "China power battery alliance 2026-03-23 and 2026-08-19",
                "domestic monthly installations across chemistries"),
}


def _read_signed(folder, cert, name):
    """Only open the requested vintage's receipt and requested CSV."""
    require(digest(cert, True) == RECEIPTS[cert] == digest(folder / "audit.json"),
            "Unchanged release and local receipt")
    signed = read(cert)
    for key, expected in signed["sha256_lf"].items():
        require(digest(ROOT / key, True) == expected, "Upstream release source hash")
    key = "files" if cert == ARCHIVE else "local_sha256"
    sha = signed[key][name]
    return rows(folder / name, sha), signed, sha


def _same(table, source, fields, label):
    """Include field names, empty cells, order and the exact printed precision."""
    require(len(table) == len(source) and list(source[0]) == list(fields), label)
    for a, b in zip(table, source, strict=True):
        require(all(a[key] == b[k] for k, key in fields.items()), label)


def _join(archive, base, inputs):
    require([r["month"] for r in archive] == months("2005-01", "2026-12")
            and [r["month"] for r in base] == CAL_DATES
            and [r["month"] for r in inputs] == DATES, "Consecutive archive, #319 and #322")
    before = [r for r in archive if r["has_base_calendar"] == "1"]
    require(len(base[0]) == 97 and len(inputs[0]) == 31, "Original column counts")
    _same(before, base, {k: k for k in list(archive[0])[:97]}, "#319 calendar mismatch")
    table = [r for r in archive if r["has_inputs"] == "1"]
    fields = {"month": "month", **{k[7:]: k for k in archive[0] if k.startswith("inputs_")}}
    _same(table, inputs, fields, "#322 input mismatch")
    require([r["month"] for r in base if r["has_cost"] == "1"] == COST
            and [r["month"] for r in base if r["vintage_gap"] == "1"] == ["2024-06"],
            "Cost coverage and retained vintage break")
    return [{k: r[key] for k, key in fields.items()} for r in table]


def _core_hash(table):
    """Restore the 15-field core in memory, using its original UTF-8 without BOM."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(table[0])[:15], extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return hashlib.sha256(stream.getvalue().encode("utf8")).hexdigest()


def _cpi():
    rates = mapped([r for r in rows(NBS) if r["series"] == "CPI" and r["measure"] == "mom"], "month")
    published = mapped(rows(CHAIN), "month")
    changes = np.array([float(rates[d]["rate_pct"]) for d in DATES])
    chain = np.cumprod(1. + changes / 100.)
    require(np.isfinite(chain).all() and np.min(chain) > 0., "Positive CPI factors")
    chain /= chain[0]
    checked = np.array([float(published[d]["cpi_chain_2020_01"]) for d in DATES])
    require(np.max(np.abs(checked-chain)) <= 1.e-10, "NBS public CPI chain")
    return chain


def _levels(table):
    require([r["month"] for r in table] == DATES, "Original monthly order")
    result = {"month": np.asarray(DATES)}
    for k, (field, *_) in SPEC.items():
        if k == "month":
            continue
        v = np.array([r[field] for r in table], dtype=np.int64 if k == "days" else np.float64)
        require(np.isfinite(v).all() and (v > 0.).all(), "Observed positive historical levels")
        result[k] = v
    days = [calendar.monthrange(*map(int, d.split("-")))[1] for d in DATES]
    require(np.array_equal(result["days"], days), "Natural month lengths")
    require(np.array_equal(result["primary"], result["sc"] + result["mica"] + result["salt"]),
            "Primary route identity")
    require(np.max(np.abs(result["cpi"] - _cpi())) <= 1.e-10, "Archived CPI chain")
    return result


def _coverage(table, a):
    quotes, usd, pairs = [np.array([int(r[k]) for r in table])
                          for k in ("lc_spot_quote_days", "sc6_quote_days", "sc6_matched_days")]
    require(np.array_equal(quotes, usd) and usd.sum() == 1396 and pairs.sum() == 1395
            and (pairs > 0).all() and (usd <= a["days"]).all()
            and np.array_equal(usd-pairs, a["month"] == "2020-05"), "Daily quote and FX coverage")
    difference = a["q"] - a["primary"]
    counts = [int(np.count_nonzero(x)) for x in (difference > 0, difference == 0, difference < 0)]
    grade = np.array([float(r["lc_output_industrial_grade_t"]) + float(r["lc_output_battery_grade_t"])
                      for r in table])
    grade_gap = np.abs(grade-a["q"])
    require(counts == [46, 22, 1] and np.count_nonzero(grade_gap) == 4 and grade_gap.max() == 1.,
            "Retain original process and grade discrepancies")
    return dict(levels=len(table), window=[DATES[0], DATES[-1]], spot_days=int(quotes.sum()),
                sc6_days=int(usd.sum()), matched_days=int(pairs.sum()), cost_months=len(COST),
                total_minus_primary=dict(zip(("positive", "zero", "negative"), counts, strict=True)),
                grade_discrepancies=int(np.count_nonzero(grade_gap)))


def load(study, edition):
    """Return private level arrays and a public, edition-invariant evidence summary."""
    require(edition in ("A", "B"), "Only A or B")
    home = Path(study)
    cal = home / "真实校准_20261225"
    archive, review, latest = _read_signed(home / "数据归档_20261227" / ("归档"+edition),
                                           ARCHIVE, "calendar.csv")
    base, census, earlier = _read_signed(cal / ("联合月历"+edition), CALENDAR, "calendar.csv")
    inputs, panel, source = _read_signed(cal / ("投入"+edition), INPUTS, "inputs.csv")
    table = _join(archive, base, inputs)
    core, provenance = read(CORE), panel["sources"]
    require(review["version"] == "20261227.1" and review["amounts_edited"] == 0
            and census["plan"]["tables"]["inputs"][1:] == [source, DATES[0], DATES[-1]]
            and panel["plan"]["core"] == [DATES[0], DATES[-1]]
            and panel["plan"]["cost"] == [COST[0], COST[-1]], "Signed historical windows")
    require(_core_hash(table) == core["core_sha256"] == provenance["core_sha256_lf"]
            and core["passed"] and provenance["distinct_core_cells"] == 897
            and provenance["lfp_months"] == 69 and provenance["sc6_days"] == 1396
            and provenance["unmatched_fx"] == ["2020-05-09"]
            and provenance["workbooks"] == {k: v["sha256"] for k, v in core["sources"].items()}
            and core["battery_common_vintage_comparison"]["battery_install_gwh"]["equal_within_1e_12_GWh"],
            "Original 15 fields and #322 workbook provenance")
    a = _levels(table)
    proof = dict(archive=review["version"], sha256=dict(calendar=latest, calendar319=earlier,
                 inputs322=source, core_lf=core["core_sha256"], workbooks=provenance["workbooks"],
                 cfets=provenance["cfets_sha256"]),
                 cells_checked=dict(calendar319=len(base)*len(base[0]), inputs322=len(inputs)*len(inputs[0])),
                 coverage=_coverage(table, a), unmatched_fx=provenance["unmatched_fx"],
                 differing_route_vintage=census["different_route_tonnes"],
                 fields={k: dict(field=f, unit=u, source=s, calculation=c) for k,(f,u,s,c) in SPEC.items()},
                 timing="Historical vintages only. No common first-release clock or gap filling.",
                 limits=["Battery-grade prices and all-grade output have different scopes.",
                         "Keep #322 routes. Do not allocate the residual to recycling.",
                         "SC6 is a quote. LFP output and installations do not measure orders or use."])
    return a, proof
