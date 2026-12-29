"""#831. Retrospective same-month industry route pattern on six frozen changes."""

from calendar import monthrange
from datetime import date, datetime
from fractions import Fraction
from pathlib import Path
import re

from .record import ROOT, VERIFY, digest, mapped, months, read, require, rows


REG = ROOT / "references/lc_evidence_dispatch_industry_route_demand_20261229.json"
MARKET = VERIFY / "lc_evidence_emp_market_20261225.json"
BATTERY = ROOT / "references/core_panel_verification_20261210.json"
SPOT = ROOT / "references/lc_evidence_late_overlap_20261225.json"
FILES = [
    REG, MARKET, BATTERY, SPOT, Path(__file__).resolve(),
    ROOT / "tests/test_lc_dispatch_industry_route_demand.py",
]
DATES = tuple(months("2025-11", "2026-05"))
INPUT = "需求与物价/路线核对/路线机制_固定输入.csv"
RECEIPTS = "9b6b065db9939576fa36c75f9451337941b6dbdaeb1d2231a43518d4291b4ac3"
COVERAGE = "1960675e5a3f302140d9d380059d6dca06101386d80ee65ae3603efae1ee34ed"
PRICES = ("archive", "display")
SIGNS = ("positive", "nonpositive", "uncertain")
GATES = ("trigger", "source_disagreement", "no_trigger", "uncertain")
PATTERNS = ("both_positive", "contradiction", "uncertain")
CENTRES = {
    "cathode_lfp": ("cathode_lfp_t", "cathode_lfp_half_t"),
    "cathode_ncm": ("cathode_ncm_total_t", "cathode_ncm_total_half_t"),
    "install_lfp": ("install_lfp_gwh", "install_lfp_half_gwh"),
    "install_ncm": ("install_ncm_gwh", "install_ncm_half_gwh"),
    "mysteel": ("mysteel_lfp_t", "mysteel_lfp_half_t"),
    "archive": ("spot_cny_per_t", "spot_archived_value_half_cny"),
    "display": ("spot_rendered_cny_per_t", "spot_rendered_half_cny_per_t"),
}
TIMING_FIELDS = (
    "quote_date", "cathode_report_date", "cathode_source_id", "cathode_source_page",
    "cathode_repeat_source_id", "mysteel_page_timestamp_cst", "mysteel_source_id",
    "install_snapshot", "install_verified_first_release", "install_source_id",
    "cpi_release_date", "cpi_basket_base_year", "cpi_source_id",
)


def interval(centre, half):
    """Construct an exact positive closed box in the archived units."""
    centre, half = Fraction(centre), Fraction(half)
    require(centre > half >= 0, "Positive level box and nonnegative half step")
    return centre - half, centre + half


def ratio(num, den):
    """Sharp positive ratio bounds, with each monthly level used once."""
    return num[0] / den[1], num[1] / den[0]


def direction(box):
    """Unit gross growth fails the strict increase condition."""
    low, high = box
    return ("positive" if low > 1 else
            "nonpositive" if high <= 1 else "uncertain")


def price_consensus(signs):
    return signs[0] if signs[0] == signs[1] else "uncertain"


def gate(price, cathode, mysteel):
    production = {cathode, mysteel}
    if production == {"positive", "nonpositive"}:
        return "source_disagreement"
    if "nonpositive" in production or price == "nonpositive":
        return "no_trigger"
    return "trigger" if (price, cathode, mysteel) == ("positive",) * 3 else "uncertain"


def pattern(materials, installations):
    if "nonpositive" in (materials, installations):
        return "contradiction"
    return "both_positive" if materials == installations == "positive" else "uncertain"


def score(previous, current):
    """Assess a contiguous pair. Boxes in the detail are gross growth factors."""
    boxes = [
        {key: interval(r[v], r[h]) for key, (v, h) in CENTRES.items()}
        for r in (previous, current)
    ]
    before, after = boxes
    cpi = interval(1 + Fraction(current["cpi_mom_pct"]) / 100,
                   Fraction(current["cpi_mom_half_pp"]) / 100)
    daily = []
    for r, b in zip((previous, current), boxes, strict=True):
        days = int(r["calendar_days"])
        require(days > 0, "Positive month exposure")
        daily.append({k: tuple(x / days for x in b[k]) for k in ("cathode_lfp", "mysteel")})
    gross = {k: ratio(ratio(after[k], before[k]), cpi) for k in PRICES}
    gross.update({k: ratio(daily[1][k], daily[0][k]) for k in daily[0]})
    for key in ("cathode", "install"):
        gross[f"{key}_relative"] = ratio(
            ratio(after[f"{key}_lfp"], after[f"{key}_ncm"]),
            ratio(before[f"{key}_lfp"], before[f"{key}_ncm"]),
        )
    signs = {k: direction(b) for k, b in gross.items()}
    signs["price_consensus"] = price_consensus([signs[k] for k in PRICES])
    gates = {k: gate(signs[k], signs["cathode_lfp"], signs["mysteel"])
             for k in (*PRICES, "price_consensus")}
    return {
        "month": current["month"],
        "previous": previous["month"],
        "gross_bounds": {k: [float(lo), float(hi)] for k, (lo, hi) in gross.items()},
        "signs": signs,
        "gates": gates,
        "pattern": pattern(signs["cathode_relative"], signs["install_relative"]),
        "first_release_confirmed": False,
        "timing": {label: {k: r[k] for k in TIMING_FIELDS}
                   for label, r in (("previous", previous), ("current", current))},
    }


def counts(values, categories):
    return {key: values.count(key) for key in categories}


def summarize(detail):
    """Only aggregate counts leave the private audit."""
    price_keys = (*PRICES, "price_consensus")
    return {
        "changes": len(detail),
        "gates": {p: counts([r["gates"][p] for r in detail], GATES) for p in price_keys},
        "unconditional_pattern": counts([r["pattern"] for r in detail], PATTERNS),
        "triggered_pattern": {p: counts([r["pattern"] for r in detail
                                        if r["gates"][p] == "trigger"], PATTERNS)
                              for p in price_keys},
        "component_directions": {
            k: counts([r["signs"][k] for r in detail], SIGNS)
            for k in detail[0]["signs"]
        },
        "price_rounding_direction_changes": sum(r["signs"]["archive"] != r["signs"]["display"]
                                               for r in detail),
    }


def _same(a, b, tolerance=0):
    return abs(Fraction(a) - Fraction(b)) <= tolerance


def _date(value):
    result = date.fromisoformat(value)
    require(result.isoformat() == value, "ISO source date")
    return result


def _source_files(folder):
    receipts = mapped(rows(folder / "来源指纹.csv", RECEIPTS), "id")
    require(len(receipts) == 28, "Complete previously frozen source receipts")
    for receipt in receipts.values():
        source = Path(receipt["path"])
        require(source.is_absolute() and source.stat().st_size == int(receipt["bytes"])
                and digest(source) == receipt["sha256"],
                f"Source bytes changed for {receipt['id']}")
    return receipts


def _archives(receipts):
    def load(key):
        x = receipts[key]
        return rows(x["path"], x["sha256"])

    registered = read(MARKET)
    require(registered["design"]["section"] == 321 and registered["design"]["primary"] == 10,
            "Registered #321 price clock")
    quote_panels = []
    joint = []
    for ed in "AB":
        for kind in ("monthly", "clocks"):
            key = f"market321_{ed}_{kind}"
            require(receipts[key]["sha256"] == registered["local_sha256"][f"{kind}.csv"],
                    "Original #321 A/B digest")
            quote_panels.append(mapped([r for r in load(key)
                                        if r["month"] in DATES and r["rank"] == "10"], "month"))
        key = f"joint321_{ed}"
        hashes = Path(receipts[key]["path"]).with_name("hashes.json")
        require(read(hashes)["core.csv"] == receipts[key]["sha256"], "Joint A/B release digest")
        joint.append(mapped([r for r in load(key) if r["month"] in DATES], "month"))
    require(all(p == quote_panels[0] for p in quote_panels) and joint[0] == joint[1]
            and set(quote_panels[0]) == set(joint[0]) == set(DATES), "Signed price rows agree")

    require(receipts["battery_workbook_20260819"]["sha256"]
            == read(BATTERY)["sources"]["battery_new"]["sha256"]
            and receipts["dongwu_smm_original"]["sha256"] == read(SPOT)["spot"]["sha256"],
            "Original price and installation workbook signatures")
    cpi = mapped([r for r in load("cpi_nbs_table") if r["month"] in DATES
                  and (r["series"], r["measure"]) == ("CPI", "mom")], "month")
    demand = mapped(load("supplement_demand_14"), "month")
    return quote_panels[0], joint[0], demand, cpi


def _validate(table, receipts, market, joint, demand, cpi):
    for i, r in enumerate(table):
        m = r["month"]
        a, j, d, n = market[m], joint[m], demand[m], cpi[m]
        yr, mo = map(int, m.split("-"))
        quote, report, snap, release = map(
            _date, (r["quote_date"], r["cathode_report_date"], r["install_snapshot"],
                    r["cpi_release_date"]),
        )
        steel = datetime.fromisoformat(r["mysteel_page_timestamp_cst"]).date()
        require(int(r["calendar_days"]) == monthrange(yr, mo)[1]
                and r["role"] == ("base" if i == 0 else "target") and quote.isoformat()[:7] == m
                and report.isoformat() == "2026-06-21" and report > quote
                and snap.isoformat() == "2026-08-19" and not r["install_verified_first_release"]
                and steel >= quote and release.isoformat()[:7] > m, "Source clocks and roles")
        require(r["cathode_source_id"] == "citic_smm_may_bridge" and r["cathode_source_page"] == "15"
                and r["cathode_repeat_source_id"] == ("citic_smm_monthly_table" if i < 6 else "")
                and r["install_source_id"] == "battery_workbook_20260819"
                and r["mysteel_source_id"] == d["lfp_mysteel_newenergy_source"]
                in receipts and r["cpi_source_id"] == f"cpi_nbs_{m}", "Source and original sample")
        require(r["spot_source_id"] == "dongwu_smm_original"
                and r["archive_quote_source_id"] == "market321_A_monthly"
                and r["quote_definition"] == "SMM battery-grade carbonate spot, Dongwu workbook F"
                and re.fullmatch(r"F[0-9]+", r["spot_table_cell"])
                and r["spot_workbook_format"] in ("0.00", "General")
                and r["trading_day_rank"] == a["rank"] == "10" and j["source_p"] == "book"
                and r["quote_date"] == a["day"] == j["day"] and a["contract"] == j["contract"]
                and _same(r["spot_cny_per_t"], a["spot"], Fraction("1e-8"))
                and _same(a["spot"], j["spot"], Fraction("1e-8")), "No quote splice")
        require((r["install_lfp_cell"], r["install_ncm_cell"]) == tuple(d["battery_cells"].split(";")[1:])
                and _same(r["install_lfp_gwh"], d["battery_install_lfp_gwh"])
                and _same(r["install_ncm_gwh"], d["battery_install_ncm_gwh"])
                and _same(r["mysteel_lfp_t"], d["lfp_mysteel_newenergy_t"]), "Demand archive matches")
        require(receipts[r["cpi_source_id"]]["sha256"] == n["raw_sha256"]
                and r["cpi_release_date"] == n["release_date"] == j["cpi_release"]
                and r["cpi_basket_base_year"] == n["basket_base_year"]
                and _same(r["cpi_mom_pct"], n["rate_pct"])
                and _same(r["cpi_chain_2020_01"], a["cpi"])
                and _same(a["cpi"], j["cpi"], Fraction("1e-12")), "CPI archive matches")
        if i:
            observed = Fraction(r["cpi_chain_2020_01"]) / Fraction(table[i-1]["cpi_chain_2020_01"])
            require(_same(observed, 1 + Fraction(r["cpi_mom_pct"]) / 100, Fraction("1e-12")),
                    "Current published CPI link agrees with archived chain")


def compute(lab):
    """Return six private retrospective comparisons and public counts. No writes."""
    registration = read(REG)
    require(registration["id"] == 831 and registration["after"] == [823, 830]
            and registration["file"] == INPUT, "Frozen #831 design")
    filename = Path(lab) / "长期补采_20261229" / INPUT
    table = rows(filename, registration["sha256"])
    require(tuple(r["month"] for r in table) == DATES, "Seven consecutive frozen levels")
    cover = rows(filename.with_name("路线机制_月份覆盖.csv"), COVERAGE)
    require(tuple(r["month"] for r in cover) == (*DATES, "2026-06")
            and cover[-1]["role"] == "outside_fixed_window"
            and cover[-1]["citic_materials_pair"] == "0", "June boundary retained")
    receipts = _source_files(filename.parent)
    _validate(table, receipts, *_archives(receipts))
    detail = [score(a, b) for a, b in zip(table[:-1], table[1:], strict=True)]
    return detail, summarize(detail)
