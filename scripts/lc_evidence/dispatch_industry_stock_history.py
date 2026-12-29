"""#837. Read signed, printed monthly refinery/downstream inventory vintages."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import re

from .record import ROOT, digest, mapped, months, read, require, rows


REG = ROOT / "references/lc_evidence_dispatch_industry_stock_history_20261229.json"
FILES = [REG, Path(__file__).resolve()]
FOLDER = "长期补采_20261229"
EARLY = "库存早段"
LATE = "库存分版"
INPUTS = (
    f"{EARLY}/逐印次原刊.csv", f"{EARLY}/来源指纹.csv",
    f"{LATE}/月表分版.csv", f"{LATE}/来源.csv", f"{LATE}/覆盖.csv",
)
MONTHS = months("2021-05", "2026-11")
AUGUST = "2023-08"
HANDOVER = ("2025-09", "2025-10")
VERSIONS = ("early_aug2023", "late_aug2023")
FIELDS = ("冶炼厂", "下游", "上下游总计")
TONNE_UNITS = {"实物吨", "吨（按原表/同指标实物量）"}
HEX = re.compile(r"[0-9a-f]{64}")
INTEGER = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class Source:
    source: str
    sha256: str
    cover: str
    listing: str
    url: str
    pdf: bool


@dataclass(frozen=True)
class Print:
    month: str
    rank: str
    name: str
    source: Source
    pages: tuple[int, ...]
    tonnes: tuple[int, int, int]

    @property
    def discrepancy(self):
        refinery, downstream, subtotal = self.tonnes
        return subtotal - refinery - downstream

    @property
    def closes(self):
        return abs(self.discrepancy) <= 1

    def detail(self):
        return {
            "source": self.source.source, "print": self.name,
            "pages": list(self.pages), "sha256": self.source.sha256,
            "cover": self.source.cover, "catalogue_or_path_date": self.source.listing,
            "url": self.source.url,
        }


def _verified_file(base, block, name, expected, cache):
    require(Path(name).name == name and "/" not in name and "\\" not in name
            and bool(HEX.fullmatch(expected)), "Invalid artifact locator")
    candidates = [base / block / "原件" / name]
    if block == EARLY:
        candidates.append(base / LATE / "原件" / name)
    path = next((p for p in candidates if p.is_file()), None)
    require(path is not None, f"Missing original artifact {name}")
    if path not in cache:
        cache[path] = digest(path)
    require(cache[path] == expected, f"Original artifact digest changed: {name}")
    return path


def _sources(base, block, table, checked):
    source_column = "edition" if block == EARLY else "source"
    cover_column = "cover" if block == EARLY else "issue_date"
    listing_column = "catalogue_or_path_date" if block == EARLY else "reported_online"
    originals = {}
    indices = {}
    for key, row in mapped(table, source_column).items():
        filename = row["file"]
        if filename:
            path = _verified_file(base, block, filename, row["sha256"], checked)
            originals[key] = Source(
                key, row["sha256"], row[cover_column], row[listing_column], row["url"],
                path.suffix.lower() == ".pdf",
            )
        else:
            require(not row["sha256"], f"Digest without original filename: {key}")
        if row.get("index_snapshot_sha256"):
            expected = row["index_snapshot_sha256"]
            _verified_file(base, block, f"{key}.index.json", expected, checked)
            indices[key] = Source(key, expected, row[cover_column], row[listing_column], row["url"], False)
    return originals, indices


def _integer(text):
    require(bool(INTEGER.fullmatch(text)), "Noninteger printed stock")
    return int(text)


def _observation(month, label, rank, name, source, pages, tonnes):
    y, m = map(int, month.split("-"))
    anchor = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    require(month == anchor.isoformat()[:7] and label == anchor.isoformat(), "Misaligned printed month label")
    nums = tuple(_integer(x) for x in tonnes)
    require(len(nums) == 3 and all(x > 0 for x in nums), "Invalid printed two-ring physical stocks")
    page_numbers = tuple(_integer(x) for x in pages.split(","))
    require(page_numbers == tuple(sorted(set(page_numbers))) and page_numbers[0] >= 1,
            "Invalid printed page locator")
    require((rank == "printed") == source.pdf, "Printed observations require a verified original PDF")
    return Print(month, rank, name, source, page_numbers, nums)


def _early_prints(table, originals, indices):
    entries = []
    for row in table:
        key = row["original_source"]
        printed = row["evidence"] == "原刊PDF"
        require(printed or row["evidence"] == "索引旁证", "Unknown early evidence category")
        rank, candidates = ("printed", originals) if printed else ("index", indices)
        require(key in candidates and row["unit"] in TONNE_UNITS, "Early evidence receipt or units")
        p = _observation(
            row["month"], row["date_label"], rank, row["edition"], candidates[key], row["page"],
            (row["refinery"], row["downstream"], row["subtotal"]),
        )
        require(row["closure_ok"] == str(p.closes) and int(row["subtotal_minus_sum"]) == p.discrepancy,
                "Early printed closure receipt disagrees")
        expected = MONTHS[0] <= p.month <= HANDOVER[0]
        require(row["in_target"] == str(expected), "Early target and bridge labels disagree")
        entries.append(p)
    return entries


def _late_prints(table, originals, coverage):
    verified = mapped(coverage, "month")
    require(set(verified) == set(months(HANDOVER[1], MONTHS[-1])), "Late monthly scope changed")
    grouped = defaultdict(dict)
    for row in table:
        if row["series"] == "SMM M2":
            key = row["month"], row["source"]
            require(row["field"] in FIELDS and row["field"] not in grouped[key], "Duplicate or unknown late field")
            grouped[key][row["field"]] = row
    links = defaultdict(set)
    entries = []
    for (month, source), fields in grouped.items():
        require(month in verified and source in originals and set(fields) == set(FIELDS),
                "Incomplete late original print")
        info = verified[month]
        dates_pages = {(x["date_label"], x["page"]) for x in fields.values()}
        require(len(dates_pages) == 1 and info["unit"] == "实物吨", "Inconsistent late label or physical units")
        (date_label, page), = dates_pages
        require(date_label == info["date_label"], "Late coverage date label mismatch")
        entries.append(_observation(
            month, date_label, "printed", source, originals[source], page,
            tuple(fields[f]["printed_tonnes"] for f in FIELDS),
        ))
        links[month].add(source)
    require(
        all(links[m] == set(row["smm_M2_prints"].split(";")) and row["smm_M2_actual"] == "三列精确值"
            for m, row in verified.items()),
        "Late exact print coverage receipt disagrees",
    )
    chart = [
        {"month": m, "locator": verified[m]["common_vintage_chart"], "rank": "chart_context"}
        for m in sorted(verified) if verified[m]["common_vintage_chart"]
    ]
    return entries, chart


def _order(p):
    return (p.source.listing or p.source.cover, p.source.source, p.name, p.pages)


def _select(month, prints):
    grouped = defaultdict(list)
    for p in prints:
        if p.source.pdf and p.rank == "printed" and p.closes:
            grouped[p.tonnes].append(p)
    if month != AUGUST:
        require(len(grouped) == 1, f"Expected one complete printed tuple for {month}")
        values, = grouped
        return {v: values for v in VERSIONS}
    require(len(grouped) == 2, "August 2023 requires two complete original printed tuples")
    dated = sorted((sorted(group, key=_order) for group in grouped.values()), key=lambda g: _order(g[0]))
    early, late = dated
    require(all(p.source.listing for p in early + late)
            and early[-1].source.listing < late[0].source.listing,
            "August 2023 print vintages overlap or have missing dates")
    return dict(zip(VERSIONS, (early[0].tonnes, late[0].tonnes), strict=True))


def _matching(prints, values):
    matched = {}
    for p in sorted(prints, key=_order):
        if p.rank == "printed" and p.source.pdf and p.closes and p.tonnes == values:
            # The same printed page may appear in both source catalogues.
            matched.setdefault((p.source.sha256, p.pages), p)
    return list(matched.values())


def _witnesses(left, right, edition):
    if edition == "A":
        before = {p.source.sha256 for p in left}
        after = {p.source.sha256 for p in right}
        proofs = before & after
    else:
        # Independent join by printed witnesses instead of a set intersection of receipts.
        proofs = {a.source.sha256 for a in left for b in right if a.source.sha256 == b.source.sha256}
    return [
        {
            "sha256": stamp,
            "left_prints": [p.detail() for p in left if p.source.sha256 == stamp],
            "right_prints": [p.detail() for p in right if p.source.sha256 == stamp],
        }
        for stamp in sorted(proofs)
    ]


def _window(month):
    return "extension_multi_source" if month < "2023-01" else "main"


def _with_stock(p):
    return {
        **p.detail(), "month": p.month, "refinery_t": p.tonnes[0], "downstream_t": p.tonnes[1],
        "subtotal_t": p.tonnes[2], "subtotal_minus_parts_t": p.discrepancy,
    }


def _compile(early, late, edition):
    primary = defaultdict(list)
    for p in early:
        if MONTHS[0] <= p.month <= HANDOVER[0]:
            primary[p.month].append(p)
    for p in late:
        primary[p.month].append(p)
    require(set(primary) == set(MONTHS), "Expected 67 consecutive original monthly labels")

    all_prints = defaultdict(list)
    for p in early + late:
        all_prints[p.month].append(p)
    choices = {m: _select(m, primary[m]) for m in MONTHS}
    series = {v: {} for v in VERSIONS}
    pairs = {v: [] for v in VERSIONS}
    for version in VERSIONS:
        witnesses = {}
        for m in MONTHS:
            r, d, t = choices[m][version]
            # Preserve original-PDF bridge rows in the early archive that extend beyond its frozen target.
            matched = _matching(all_prints[m], (r, d, t))
            witnesses[m] = matched
            series[version][m] = {
                "refinery_t": r, "downstream_t": d, "subtotal_t": t,
                "subtotal_minus_parts_t": t - r - d, "window": _window(m),
                "prints": [p.detail() for p in matched],
            }
        for a, b in zip(MONTHS[:-1], MONTHS[1:], strict=True):
            same = _witnesses(witnesses[a], witnesses[b], edition)
            pairs[version].append({"left": a, "right": b, "same_print": bool(same), "witnesses": same})

    require(
        all(series[VERSIONS[0]][m] == series[VERSIONS[1]][m] for m in MONTHS if m != AUGUST),
        "August 2023 is the only permitted difference between the two retrospective histories",
    )
    rejected = [_with_stock(p) for p in early + late if p.rank == "printed" and not p.closes]
    indexed = [_with_stock(p) for p in early if p.rank == "index"]
    return {"months": list(MONTHS), "series": series, "pairs": pairs,
            "rejected_prints": rejected, "index_evidence": indexed}


def _public(private, hashes, checked):
    versions = {}
    for version, edges in private["pairs"].items():
        matched = sum(edge["same_print"] for edge in edges)
        seam, = [x for x in edges if (x["left"], x["right"]) == HANDOVER]
        windows = {}
        for label, member in (
            ("extension_multi_source", lambda x: x["right"] < "2023-01"),
            ("extension_to_main", lambda x: x["right"] == "2023-01"),
            ("main", lambda x: x["left"] >= "2023-01"),
        ):
            selected = [x for x in edges if member(x)]
            windows[label] = {"adjacent_pairs": len(selected),
                              "same_pdf_pairs": sum(x["same_print"] for x in selected)}
        versions[version] = {
            "months": len(private["months"]), "adjacent_pairs": len(edges), "same_pdf_pairs": matched,
            "across_print_pairs": len(edges) - matched, "windows": windows,
            "september_october_2025_same_pdf": seam["same_print"],
            "september_october_2025_original_pdf_count": len(seam["witnesses"]),
            "one_tonne_printed_difference_months": sum(
                abs(record["subtotal_minus_parts_t"]) == 1 for record in private["series"][version].values()
            ),
        }
    return {
        "first_month": MONTHS[0], "last_month": MONTHS[-1],
        "extension_months": sum(_window(m) == "extension_multi_source" for m in MONTHS),
        "main_months": sum(_window(m) == "main" for m in MONTHS),
        "retrospective_prints": True, "versions": versions,
        "signed_artifacts_rechecked": len(checked),
        "rejected_prints": len(private["rejected_prints"]),
        "index_observations_retained": len(private["index_evidence"]),
        "chart_context_months": len(private["chart_context"]),
        "inputs_sha256": hashes,
    }


def load(lab, edition="A"):
    """Return private rows and aggregate coverage. Both editions read the same signed originals."""
    require(edition in {"A", "B"}, "Expected inventory receipt edition A or B")
    base = Path(lab) / FOLDER
    hashes = read(REG)["inputs_sha256"]
    require(set(hashes) == set(INPUTS) and all(HEX.fullmatch(h) for h in hashes.values()),
            "Unexpected #837 input registry")
    early, early_source, late, late_source, coverage = (rows(base / f, hashes[f]) for f in INPUTS)
    checked = {}
    originals, indices = _sources(base, EARLY, early_source, checked)
    old = _early_prints(early, originals, indices)
    originals, _ = _sources(base, LATE, late_source, checked)
    recent, chart = _late_prints(late, originals, coverage)
    private = _compile(old, recent, edition)
    private["chart_context"] = chart
    return private, _public(private, hashes, checked)
