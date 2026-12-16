"""Extend the sealed offline cost review with release-dated gap comparisons."""

import argparse
import json
import re
from datetime import date
from pathlib import Path

from review import HERE, ROOT, STAGE, assemble, filename, get, rows, sha, validate
from review import render as base_page
from review import source_hashes as original_sources

REGISTRY = ROOT / "references/lc_phase1_spring_20261216.json"
MIXING = STAGE / "lc_phase1_endpoint_mixing_20261216.csv"
DATES = STAGE / "lc_phase1_endpoint_dates_20261216.csv"
SCORES = (
    "without_M",
    "direct_informed",
    "endpoint_informed",
    "supplement_informed",
    "direct_fixed",
    "endpoint_fixed",
    "supplement_fixed",
)
SCRIPT = HERE / "comparison.js"
STYLE = HERE / "comparison.css"


def source_hashes():
    items = [
        Path(__file__),
        HERE / "check_complete.py",
        SCRIPT,
        STYLE,
        REGISTRY,
        DATES,
        MIXING,
        filename("spring"),
        filename("spring_signal"),
        filename("endpoint_audit"),
    ]
    return {**original_sources(), **{f.relative_to(ROOT).as_posix(): sha(f) for f in items}}


def nbs(url):
    validate(re.fullmatch(r"https://www\.stats\.gov\.cn/[A-Za-z0-9_./-]+\.html", url))
    return url


def gap_schedule(spring):
    registry = json.loads(REGISTRY.read_text(encoding="utf8"))
    sources = registry["sources"]
    gaps = []
    dates = rows(DATES)
    validate(len(dates) == 31 and sum(int(r["months"]) for r in dates) == 34)
    for issue, calendar in sorted(registry["cancelled"].items()):
        _, m, part = issue.split("_")
        year, month = map(int, m.split("-"))
        label = f"{year} 年 {month} 月" + "上中下"[int(part) - 1] + "旬"
        pair = [r for r in spring["derived_only"] if r["cancelled"] == issue]
        [window] = [r for r in dates if r["months"] == "2" and r["start"] < m < r["end"]]
        validate(len(pair) == 2 and {r["item"] for r in pair} == {"acid", "naoh"})
        [(link, published)] = {(r["url"], r["available"]) for r in pair}
        validate(all(r["calendar"] == calendar and r["explicit_advice"] == (m == "2024-02") for r in pair))
        validate(date.fromisoformat(published) <= date.fromisoformat(window["m_release"]))
        gaps.append(
            {
                "when": label,
                "schedule": nbs(sources[calendar]["url"]),
                "page": nbs(link),
                "published": published,
                "start": window["start"],
                "end": window["end"],
                "ready": window["m_release"],
                **{r["item"]: r["price_cny_t"] for r in pair},
            }
        )
    validate(len(gaps) == 3)
    return gaps, nbs(sources["answer24"]["url"])


def comparison_data():
    spring, signal, audit = [get(k) for k in ("spring", "spring_signal", "endpoint_audit")]
    for record in (spring, signal, audit):
        for rel, h in record["sha256_lf"].items():
            validate(sha(ROOT / rel) == h)
    validate(
        audit["first_order_only"] and not audit["industry_estimation"] and not signal["structural_estimates"]
    )
    validate(
        (
            audit["adjacent"],
            audit["two_month_contrasts"],
            audit["total_target_months"],
            audit["inserted_monthly_values"],
            signal["sigma"],
        )
        == (28, 3, 34, 0, 0.001)
    )
    summary = spring["local_counts"]
    coverage = {
        r["series"]: r for r in spring["coverage"] if r["report_hold_days"] == 0 and r["field"] == "PQUM"
    }
    [visible] = {r["at_next_month_end"] for r in coverage.values()}
    for k in ("published", "supplement"):
        validate(coverage[k]["eventually"] == summary[k + "_joint"])
    reference = assemble()["mixing"]
    grid = {}
    for row in rows(MIXING):
        keys = [row[x] for x in ("target", "cutoff", "form", "lag")]
        g = float(row["gamma"]) * 4
        validate(
            g.is_integer() and row["plan"] == ("PQM_round_R" if keys[1] in ("5", "10") else "PQM_round")
        )
        key = "|".join(keys + [str(int(g))])
        values = [float(row[k]) for k in SCORES]
        validate(key not in grid and [values[i] for i in (0, 1, 4)] == reference[key])
        if not g:
            validate(all(abs(a - b) < 1e-11 for a, b in zip(values[1:4], values[4:], strict=True)))
        grid[key] = values
    validate(grid.keys() == reference.keys() and len(grid) == 320)
    gaps, advice = gap_schedule(spring)
    return {
        "grid": grid,
        "gaps": gaps,
        "advice": advice,
        "visible": visible,
        "direct": summary["published_joint"],
        "more": summary["supplement_joint"],
    }


def render():
    page = base_page()
    data = json.dumps(comparison_data(), ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    # Extend through unique anchors. The four-view build and its checks remain reproducible.
    additions = [
        ("</style>", STYLE.read_text(encoding="utf8") + "\n    </style>"),
        (
            '<script id="payload"',
            '<script type="application/json" id="comparison">'
            + data
            + '</script>\n    <script id="payload"',
        ),
        (
            "[cost, coverage, experiment, verification][A.page]();",
            "[cost, coverage, experiment, verification, comparison][A.page]();",
        ),
        (
            "if (A.page === 0 || A.page === 2) render();",
            "if (A.page === 0 || A.page === 2 || A.page === 4) render();",
        ),
        (
            "let rows = [];\n        if (A.page === 0) {",
            "let rows = [];\n        if (A.page === 4) rows = compareRows();\n        else if (A.page === 0) {",
        ),
        ("三旬缺报月份不按零填补。", "三次春节停发保留缺失，详见「缺口对照」。"),
        ("'缺少 ' + current.gaps.join('、') + '原页'", "'春节停发 ' + current.gaps.join('、') + '报告'"),
        (
            "      render();\n    </script>",
            SCRIPT.read_text(encoding="utf8") + "\n      render();\n    </script>",
        ),
    ]
    for before, after in additions:
        validate(page.count(before) == 1)
        page = page.replace(before, after)
    validate(not re.search(r"(?i)(?:[a-z]:[\\/]users[\\/]|file:///|/home/|/users/|/desktop/)", page))
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    path = p.parse_args().out
    validate(path.suffix.lower() == ".html")
    result = render()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(result)
    print(sha(path))
