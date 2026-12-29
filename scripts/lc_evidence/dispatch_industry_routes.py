"""#832. Signed monthly route observations and conditional Q/U boxes only."""
from calendar import monthrange
from pathlib import Path

import numpy as np

from .record import ROOT, VERIFY, digest, mapped, months, read, require, rows


REG = ROOT / "references/lc_evidence_dispatch_industry_scale_20261229.json"
OLD = VERIFY / "lc_evidence_emp_routes_20261225.json"
LATE = VERIFY / "lc_evidence_emp_late_20261225.json"
FILES = [REG, OLD, LATE, Path(__file__).resolve(),
         ROOT / "tests/test_lc_dispatch_industry_routes.py"]
# The local ledger binds the source PDFs, their receipts, archived listings,
# A/B tables and the upstream release certificates independently of #832.
LEDGER = "65d0529546889dde65dab495794b8652584b3b5997bb33b13346c2eccfcd43b6"
DATES = tuple(months("2023-01", "2026-07"))
Q = ("sc_t", "mica_t", "salt_t")
RATE = ("sc_pct", "mica_pct", "salt_pct")
FIELDS = Q + ("recycle_t", "total_t") + RATE
BREAKS = ["2023-02", "2023-10", "2026-03", "2026-07"]


def _sources(folder, home):
    ledger = mapped(rows(folder / "input_sha256.csv", LEDGER), "key")
    pdf = {}
    for key, entry in ledger.items():
        scope, name = key.split("/", 1)
        path = {"work": home, "repo": ROOT}[scope] / name
        require(digest(path, lf=scope == "repo") == entry["sha256"], "Upstream source digest")
        if path.suffix == ".pdf":
            receipt = read(path.with_suffix(".json"))
            require(receipt["sha256"] == entry["sha256"], "PDF receipt")
            pdf[path.stem] = receipt
    require(len(ledger) == 40 and len(pdf) == 11, "Signed report coverage")
    return pdf


def _tables(cert, home, name, filenames):
    """Check both archival copies before using the first one's signed data."""
    receipt = read(cert)
    for key, sha in receipt["sha256_lf"].items():
        require(digest(ROOT / key, True) == sha, "Upstream release dependency")
    for lane in ("A", "B"):
        folder = home / "真实校准_20261225" / (name + lane)
        require(digest(folder / "audit.json", True) == digest(cert, True), "A/B release")
        for file in filenames:
            require(digest(folder / file) == receipt["local_sha256"][file], "A/B route table")
    first = home / "真实校准_20261225" / (name + "A")
    return [rows(first / file, receipt["local_sha256"][file]) for file in filenames]


def _paired(row, late):
    """Match all four flows, total and three rates without borrowing an edition."""
    return all(row[k] == late[k.replace("_t", "").replace("_pct", "_rate")] for k in FIELDS)


def _reconcile(full, single, old, editions, targets, pdf):
    require(tuple(r["month"] for r in full) == DATES and
            tuple(r["month"] for r in single) == DATES[-29:], "Contiguous month order")
    require(len(old) == 42 and all(all(r[k] == value for k, value in base.items())
            for r, base in zip(full[:-1], old, strict=True)), "Original #320 rows")
    require([r["month"] for i, r in enumerate(full) if i and
             r["report"] != full[i-1]["report"]] == BREAKS, "Original edition switches")
    for r in full:
        receipt = pdf[r["report"]]
        require(r["month_end"] == r["month"] + "-" + r["days"] < r["report_date"]
                and r["status"] == "selected" and receipt["sha256"] == r["sha256"]
                and receipt["url"] == r["source_url"], "Closed report and source URL")
    target = mapped(targets, "month")[DATES[-1]]
    require(target["status"] == "paired" and target["report"] == full[-1]["report"] == "th0828"
            and target["issued"] == full[-1]["report_date"] and target["posted"] == full[-1]["posted"]
            and _paired(full[-1], target), "July extension from #326")
    issue = [r for r in editions if r["report"] == "th0828"]
    require(len(issue) == 29 and len(editions) == 87, "Late edition inventory")
    for r, ref, original in zip(single, full[-29:], issue, strict=True):
        require(r["report"] == "th0828" and r["sha256"] == pdf["th0828"]["sha256"]
                and (r["q_page"], r["rate_page"]) == ("13", "14")
                and r["report_date"] == original["issue"] == "2026-08-28"
                and r["posted"] == original["posted"] == "2026-08-28"
                and original["complete"] == "True" and r["month"] == original["month"]
                and r["selected_report"] == ref["report"] and _paired(r, original)
                and all(r[c] == ref[c] for c in FIELDS + ("month_end", "days")),
                "Same-report observations and historical overlap")


def _panel(data):
    stamps = tuple(r["month"] for r in data)
    days = np.array([monthrange(*map(int, m.split("-")))[1] for m in stamps])
    require(all(str(d) == r["days"] and not r["recycle_pct"]
                for d, r in zip(days, data, strict=True)), "Calendar days and absent recycling rate")
    require(all(r[c].isdecimal() for r in data for c in Q + RATE), "Published integer precision")
    q = np.array([[r[c] for c in Q] for r in data], dtype=float)
    rate = np.array([[r[c] for c in RATE] for r in data], dtype=float)
    require(np.all(np.isfinite(q)) and np.all(q > 5) and np.all((rate > .5) & (rate <= 100)),
            "Positive printed data and defined sensitivity boxes")
    return dict(month=stamps, q=q, rate=rate, days=days)


def _windows(full, single):
    # The cutoff is both the last level in early19 and the anchor in later11.
    return {name: _panel(data) for name, data in (
        ("single29", single), ("early19", single[:19]), ("later11", single[18:]),
        ("full43", full), ("first9", full[:9]), ("later34", full[9:]))}


def load(lab):
    """Return separate panels and a public, aggregate-only provenance summary."""
    lab = Path(lab).resolve()
    home = lab.parents[1]
    folder = lab / "长期补采_20261229" / "工艺复核"
    plan = read(REG)
    signed = plan["sha256"]
    require(plan["id"] == 832 and set(signed) == {"routes.csv", "single_th0828.csv", "summary.json"},
            "Registered input set")
    full = rows(folder / "routes.csv", signed["routes.csv"])
    single = rows(folder / "single_th0828.csv", signed["single_th0828.csv"])
    require(digest(folder / "summary.json") == signed["summary.json"], "Coverage digest")
    meta = read(folder / "summary.json")
    require(meta["breaks"] == BREAKS and meta["no_shared_edition"] == ["2023-10"]
            and (meta["months"], meta["common_322"], meta["after_322"]) == (43, 33, 10),
            "Historical overlap and unsupported edge")
    pdf = _sources(folder, home)
    old, = _tables(OLD, home, "工艺", ["routes.csv"])
    editions, targets = _tables(LATE, home, "工艺延后", ["th_editions.csv", "th_targets.csv"])
    _reconcile(full, single, old, editions, targets, pdf)
    panels = _windows(full, single)
    summary = dict(levels={k: len(v["month"]) for k, v in panels.items()},
                   reports=len(pdf), signed_inputs=meta["sources_signed"],
                   edition_changes=len(BREAKS), unsupported_edges=len(meta["no_shared_edition"]),
                   registered_sha256=signed, ledger_sha256=LEDGER,
                   upstream_sha256_lf={p.name: digest(p, True) for p in (OLD, LATE)},
                   pdf_sha256={key: receipt["sha256"] for key, receipt in pdf.items()})
    return panels, summary


def limits(panel, mode, half):
    """Positive unlogged boxes. Input rates use percentage points, not shares."""
    require(mode in ("month", "day") and half in (0, .5, 5), "Registered scale and precision")
    q, rate, days = (np.asarray(panel[k], dtype=float) for k in ("q", "rate", "days"))
    require(q.ndim == 2 and q.shape[1] == 3 and len(q) and q.shape == rate.shape
            and days.shape == (len(q),), "Three routes and one day count per row")
    pp = .5 if half else 0.
    require(np.isfinite(q).all() and np.all(q > half) and np.isfinite(rate).all()
            and np.all((rate > pp) & (rate <= 100)) and np.isfinite(days).all()
            and np.all(days > 0), "Positive ratio endpoints")
    scale = days[:, None] if mode == "day" else 1.
    lo = (q-half) / (((rate+pp)/100) * scale)
    hi = (q+half) / (((rate-pp)/100) * scale)
    require(np.isfinite(hi).all() and np.all((lo > 0) & (lo <= hi)), "Finite ordered box")
    return lo, hi
