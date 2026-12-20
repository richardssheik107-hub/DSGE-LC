"""Audit order coverage and the ordinary seller-delay clause against frozen D's local thresholds."""
import argparse
import re
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import stock_service_report as service
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

SCOPE = HERE / "delivery_rights_scope.json"
REF = ROOT / "references/lc_evidence_delivery_rights_20261220.json"
OUT = VERIFY / "lc_evidence_delivery_rights_20261220.json"
FILES = [Path(__file__).resolve(), SCOPE, REF, service.OUT, *service.FILES]
PLAN = read(SCOPE)
CATALOG = read(REF)["sources"]
EVENTS = PLAN["threshold"]["events"]
DAYS = PLAN["threshold"]["months_as_hypothetical_charge_days"]


def receipt(source, path):
    require(path.stat().st_size == source["size"] and digest(path) == source["sha256"],
            "Disclosed PDF changed: " + path.name)
    import pypdfium2 as pdf
    with pdf.PdfDocument(str(path)) as doc:
        require(len(doc) == source["pages"], "PDF page count")
        for num, words in source["locators"].items():
            page = doc[int(num)-1]
            text = page.get_textpage()
            try:
                s = re.sub(r"\s+", "", text.get_text_bounded())
                require(all(word in s for word in words), f"{path.name} page {num} failed")
            finally:
                text.close()
                page.close()


def documents(raw):
    seen = set()
    checks = []
    for k, src in CATALOG.items():
        host = urlsplit(src["url"]).hostname
        require(host in {"static.cninfo.com.cn", "reportdocs.static.szse.cn"}
                and src["url"] == src["final"] and src["url"].startswith("https://")
                and datetime.fromisoformat(src["retrieved"]).tzinfo is not None
                and re.fullmatch(r"[a-f0-9]{64}", src["sha256"]) and src["sha256"] not in seen
                and all(1 <= int(pg) <= src["pages"] and words for pg, words in src["locators"].items()),
                "Document identity")
        seen.add(src["sha256"])
        if raw is not None:
            receipt(src, raw / (k + ".pdf"))
        checks.append(dict(key=k, sha256=src["sha256"], pages=len(src["locators"]),
                           markers=sum(len(x) for x in src["locators"].values())))
    require(len(seen) == 16, "Source coverage")
    return checks


def coverage(observations):
    # Aggregate orders can be split arbitrarily across two different salts.
    seen = {}
    for firm, period, source, *values in observations:
        require(source in CATALOG, "Missing primary document")
        b, h, total, orders, percent = map(D, values)
        require(min(b, h, orders) >= 0 and total > 0 and b+h == total
                and abs(100*orders/total-percent) <= D("0.005"), "Stock or coverage mismatch")
        key = firm, period
        if key in seen:
            require(values == seen[key][0] and source not in seen[key][1], "Duplicate version mismatch")
            seen[key][1].append(source)
        else:
            seen[key] = values, [source]
    ans = []
    for (firm, period), (values, sources) in sorted(seen.items()):
        b, h, total, orders, percent = map(D, values)
        # No assertion of an order-to-lot assignment or legal title.
        lower = max(D(0), b-orders)
        ans.append(dict(firm=firm, period=period, sources="+".join(sources), carbonate_t=float(b),
                        hydroxide_t=float(h), stock_t=float(total), orders_t=float(orders),
                        coverage_pct=float(percent), unmatched_min_t=float(lower),
                        unmatched_min_rounded_t=float(max(D(0), lower-D("0.01"))),
                        unmatched_max_t=float(b), free_low_t=0., free_high_t=float(b)))
    return ans


def categories(records):
    sale = records[0]
    rh, tl = PLAN["rh_2019"], PLAN["tianli_2023"]
    provision = D(str(sale["carbonate_t"]))*(D(rh["carrying_yuan_t"])-D(rh["net_realizable_yuan_t"]))/10000
    require(sale["firm"] == "RH" and sale["period"] == "2019-12"
            and abs(provision-D(rh["provision_wan"])) < D(".005"), "Inventory provision")
    physical = sum(map(D, tl["location_t"]))
    sent, inventory = D(tl["dispatched_t"]), D(tl["annual_product_t"])
    raw = sum(map(D, tl["raw_test_t"]))
    require(physical+sent > inventory and raw > inventory, "Separate reporting scopes")
    return dict(rh_provision_wan=float(provision), tian_locations_t=float(physical),
                tian_shipped_t=float(sent), tian_named_total_t=float(physical+sent),
                tian_annual_t=float(inventory), tian_raw_test_t=float(raw))


def ordinary(required, days, rate, basis=1.):
    """Extra benefits relative to the same resale proceeds. No assumed recovery of other claims."""
    require(days in DAYS and rate == 0.0001 and np.isfinite(basis) and basis > 0
            and np.isfinite(required).all() and (required > 0).all(), "Ordinary late fee only")
    return np.maximum(0., required-rate*days*basis), required/(rate*days)


def comparisons(parent, folder=None):
    spec = PLAN["threshold"]
    rights = PLAN["rights"]
    rate = float(rights["gcsign_daily"])
    require(rate == float(rights["guocheng_daily"]) and spec["matched_basis"] == 1
            and spec["price_adjustment"] == 0 and EVENTS == list(service.MASKS)
            and DAYS == [28, 29, 30, 31], "Ordinary scenario")
    if folder is not None:
        require(digest(folder / "index.json") == parent["index"], "Frozen D block index")
        index = read(folder / "index.json")
        check_hashes(index, service.run_d.FILES)
        require(index["scope"] == parent["scope"] and np.array_equal(index["eps"], service.BRANCHES),
                "Frozen kernel")
    results = []
    baseline = None
    for a, record in enumerate(parent["arms"]):
        if folder is not None:
            values, rebuilt = service.arm(folder, index, a, baseline)
            if baseline is None:
                baseline = values
            require(record == rebuilt, "43f replay changed")
        for name in EVENTS:
            u = record["thresholds"][name]
            # The two transforms are increasing over this positive support. Median is exact here.
            cut = np.array([u["low"], u["median"], u["high"]])
            for n in DAYS:
                short, basis = ordinary(cut, n, rate)
                require(short.min() > 0, "Recheck quantiles when the shortfall crosses zero")
                if folder is not None:
                    full = ordinary(values[name], n, rate)
                    for actual, bound in zip(full, (short, basis), strict=True):
                        for x, y in zip(service.summary(actual).values(), bound, strict=True):
                            close(x, y, 1e-12)
                results.append(dict(arm=a, event=name, branches=int(service.MASKS[name].sum()),
                                    days=n, fee_share=n*rate, other_low=float(short[0]),
                                    other_median=float(short[1]), other_high=float(short[2]),
                                    basis_low=float(basis[0]), basis_median=float(basis[1]),
                                    basis_high=float(basis[2])))
    return results


def payload(raw=None, folder=None):
    parent = service.validate(read(service.OUT))
    files = documents(raw)
    stock = coverage(PLAN["observations"])
    require(len(stock) == 6 and sum("+" in r["sources"] for r in stock) == 2, "Dates and versions")
    return dict(sha256_lf=fingerprints(FILES), version=PLAN["version"], files=files, orders=stock,
                categories=categories(stock), weights=parent["scope"]["weights"], index=parent["index"],
                states=sum(x["n"] for x in parent["arms"]), ordinary=comparisons(parent, folder),
                joint_firm_months_observed=0, realized_penalty_used=False, structural_change=False)


def validate(record):
    check_hashes(record, FILES)
    expected = payload()
    require(all(record.get(k) == x for k, x in expected.items()) and set(record) == set(expected) | {"local_sha256"},
            "Changed results or scope")
    receipts = record["local_sha256"]
    require(set(receipts) == {"documents.csv", "orders.csv", "conditional.csv"}
            and all(re.fullmatch(r"[0-9a-f]{64}", s) for s in receipts.values()), "Local receipts")
    return record


def run(raw, folder, out):
    info = payload(raw, folder)
    return validate(finish(private_directory(out), info, {"documents.csv": info["files"],
                          "orders.csv": info["orders"], "conditional.csv": info["ordinary"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "folder", "out"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.raw or args.folder or args.out:
        require(args.raw and args.folder and args.out, "Supply all private inputs and a new destination")
        report = run(args.raw, args.folder, args.out)
        if args.publish:
            write_json(OUT, report)
    else:
        require(not args.publish, "Original inputs required to publish")
        report = validate(read(OUT))
    print(len(report["files"]), sum(x["pages"] for x in report["files"]),
          report["states"], len(report["ordinary"]))
