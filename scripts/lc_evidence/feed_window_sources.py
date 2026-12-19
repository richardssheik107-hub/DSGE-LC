"""Read archived first-party disclosures and match survey weeks to warehouse receipts."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

from .record import ROOT, HERE, doc, digest, intake, mapped, private_directory
from .record import read, require, rows, write_json

SOURCES = ROOT / "references/lc_evidence_feed_window_20261219.json"
CATALOG = read(SOURCES)
SPEC = HERE / "feed_window_scope.json"
PLAN = read(SPEC)
FILES = [SOURCES, SPEC, doc("gfex_extra"), doc("intake"), Path(__file__).resolve()]


def acquire(directory):
    """One public HTTPS request per listed asset. Keep revised files separate."""
    import requests

    out = private_directory(directory)
    report = {}
    for i, (key, r) in enumerate(CATALOG["sources"].items()):
        if i:
            time.sleep(2.5)
        path = out / r["file"]
        try:
            response = requests.get(r["url"], timeout=(9, 65))
            response.raise_for_status()
            now = datetime.now(timezone.utc).isoformat()
            if path.suffix == ".pdf":
                require(response.content.startswith(b"%PDF"), "Unexpected PDF response")
            else:
                require("text/html" in response.headers.get("Content-Type", "")
                        and len(response.content) > 1000, "Unexpected HTML response")
            with path.open("xb") as f:
                f.write(response.content)
            meta = {
                "url": r["url"], "final_url": response.url, "received_utc": now,
                "http": response.status_code, "modified": response.headers.get("Last-Modified"),
                "bytes": len(response.content), "sha256": digest(path),
            }
            write_json(out / (key + ".json"), meta)
            report[key] = "exact" if meta["sha256"] == r["sha256"] else "changed"
        except (requests.RequestException, ValueError) as exc:
            report[key] = str(exc)[:400]
    write_json(out / "retrieval.json", report)
    require(set(report.values()) == {"exact"}, "New retrieval differs. Inspect retrieval.json.")


def check_sources(directory):
    """Validate the archived bytes as well as page locations. No requests."""
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup

    result = []
    for key, desc in CATALOG["sources"].items():
        path = directory / desc["file"]
        meta = read(directory / (key + ".json"))
        require(meta["url"] == desc["url"] and meta["http"] == 200, key)
        require(path.stat().st_size == meta["bytes"] == desc["bytes"]
                and digest(path) == meta["sha256"] == desc["sha256"], "Changed source: " + key)
        document = pdf.PdfDocument(path) if path.suffix == ".pdf" else None
        try:
            for loc, anchors in desc["locate"].items():
                if document is None:
                    body = "".join(BeautifulSoup(path.read_bytes(), "html.parser").stripped_strings)
                else:
                    page = document[int(loc) - 1]
                    textpage = page.get_textpage()
                    try:
                        body = "".join(textpage.get_text_bounded().split())
                    finally:
                        textpage.close()
                        page.close()
                require(all(token in body for token in anchors), f"Recheck {key} page {loc}")
                result.append(dict(source=key, file=desc["file"], url=desc["url"], date=desc["date"],
                                   pdf_page=loc, printed=desc["print"], unit=desc["unit"],
                                   obtained=meta["received_utc"], sha256=meta["sha256"]))
        finally:
            if document is not None:
                document.close()
    return result


def warehouse_table(inventory, daily, details):
    """Locations in the December notice only. No substring matches for factory names."""
    groups = defaultdict(dict)
    for line in details:
        d, k = line["date"], line["warehouse"]
        require(k not in groups[d], "Repeated location")
        amount = int(line["today"])
        require(amount >= 0 and int(line["last"]) + int(line["reg"]) - int(line["logout"]) == amount,
                "Warehouse movement")
        groups[d][k] = amount
    names = PLAN["warehouse_names"]
    start = max(PLAN["start"] + "-01", CATALOG["sources"][PLAN["warehouse_notice"]]["date"])
    dates = sorted(d for d in set(inventory) & set(daily)
                   if start <= d and d[:7] <= PLAN["end"])
    records = []
    scale = PLAN["tonnes_per_lot"]
    for d in dates:
        day = daily[d]
        total = int(day["total"])
        survey = inventory[d]
        others = float(survey["other_t"])
        require(total >= 0 and others > 0, "Valid observations")
        group = groups.get(d)
        require((group is not None) == (day["mirror"] == "True"), "Availability of locations")
        subtotal = wuxi = exclude = None
        if group is not None:
            require(sum(group.values()) == total, "Receipts by location")
            # Absence in the exhaustive allocation of this day's total permits zero only here.
            subtotal = sum(group.get(k, 0) for k in names) * scale
            wuxi = group.get("五矿无锡", 0) * scale
            exclude = subtotal - max(group.get(k, 0) for k in names) * scale
        records.append(dict(date=d, matched=group is not None, overlap=day["fx168"] == "True",
                            survey_other_t=others, survey_all_t=float(survey["stock_t"]),
                            all_receipts_t=total * scale, selected_t=subtotal, wuxi_t=wuxi,
                            omit_largest_t=exclude))

    matched = [v for v in records if v["matched"]]
    require(matched, "No contemporaneous warehouse observations")
    tol = PLAN["max_rounding_t"]

    def fails(r, amount):
        return amount > r["survey_other_t"] + tol

    exceptions = [v for v in matched if fails(v, v["selected_t"])]
    omitted = {k: sum(fails(v, v["selected_t"] - scale * groups[v["date"]].get(k, 0))
                      for v in matched) for k in names}
    stats = dict(first=dates[0], last=dates[-1], aligned=len(records), details=len(matched),
                 no_details=len(records) - len(matched),
                 dual_source_totals=sum(v["overlap"] for v in matched),
                 incompatible=[v["date"] for v in exceptions],
                 conflicts_with_second_total=sum(v["overlap"] for v in exceptions),
                 omit_one=omitted, omit_largest=sum(fails(v, v["omit_largest_t"]) for v in matched),
                 max_ratio=max(v["selected_t"] / v["survey_other_t"] for v in matched),
                 above_all_survey=sum(v["selected_t"] > v["survey_all_t"] + tol for v in matched))
    return stats, records


def warehouse(home):
    known = read(doc("gfex_extra"))["local_sha256"]

    def inputs(name):
        return rows(home / "补采_期货/数据表" / name, known[name])

    return warehouse_table(mapped(intake(home, "lc_inventory.csv"), "date"),
                           mapped(inputs("warrants.csv"), "date"), inputs("warehouses.csv"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--acquire", type=Path, required=True, help="New private directory")
    acquire(cli.parse_args().acquire)
