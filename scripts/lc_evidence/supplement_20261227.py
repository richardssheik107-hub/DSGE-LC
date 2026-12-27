"""Build and check the December 27 source index without publishing observations."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
CAT = ROOT / "data/catalog/20261227_supplement"
INDEX = CAT / "sources.csv"
RECEIPT = CAT / "checks.json"
FIELDS = ("series", "period", "field", "source", "published", "status", "url")
INPUTS = {
    "trade": ("08_trade25/data.csv", "06_trade/data.csv"),
    "trade_check": ("08_trade25/mysteel_checks.csv", "06_trade/steel_import.csv",
                    "06_trade/precise_export.csv"),
    "use": ("05_use/prior.csv", "05_use/data.csv"),
    "smm": ("03_smm/data.csv",),
    "mysteel": ("04_steel/data.csv",),
    "output": ("02_output/data.csv",),
    "spot": ("01_spot/public_daily_202607_11.csv",),
    "spot_check": ("01_spot/data.csv",),
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def months(first, n):
    return [f"{first+i//12}-{i%12+1:02d}" for i in range(n)]


def coverage(rows):
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        require(tuple(row) == FIELDS, "unexpected public column")
        s, d, k, src, pub, status, url = (row[f] for f in FIELDS)
        require(s in INPUTS and src and k and status, "missing metadata")
        u = urlsplit(url)
        require(u.scheme in ("http", "https") and u.hostname and not u.username
                and not u.password and u.query in ("", "from=finance",
                "id=44fa8de4d8152508c1da28f00c9592b7"), "unexpected source URL")
        require(not any(v.startswith(("=", "+", "-", "@")) for v in row.values()), "CSV formula")
        key = (s, d, k, src if s == "output" else "")
        require(key not in seen, "duplicate observation")
        seen.add(key)
        groups[s].append(row)
    expected = dict(trade=46, trade_check=46, use=33, smm=90, mysteel=80,
                    output=72, spot=103, spot_check=7)
    require({s: len(g) for s, g in groups.items()} == expected, "incomplete index")
    pairs = {(d, k) for d in months(2025, 23) for k in ("import", "export")}
    for s in ("trade", "trade_check"):
        require({(x["period"], x["field"]) for x in groups[s]} == pairs, "trade coverage")
    use = {x["period"]: x["status"] for x in groups["use"]}
    require(sorted(use) == months(2024, 33) and list(use.values()).count("strict") == 18
            and sum(use[d] == "strict" for d in months(2024, 33)[7:]) == 16, "use flags")
    for s, width in (("smm", 5), ("mysteel", 4), ("output", 4)):
        keys = Counter((r["period"], r["source"] if s == "output" else "") for r in groups[s])
        require(set(keys.values()) == {width}, "incomplete component group")
    weeks = {date.fromisoformat(x["period"]) for x in groups["smm"]}
    require(weeks == {date(2026, 8, 27) + timedelta(weeks=i) for i in range(18)}, "SMM dates")
    require(sum(x["status"] == "new" for x in groups["mysteel"]) == 32, "stock vintage")
    require(Counter(x["status"] for x in groups["spot"]) ==
            {"public_proxy": 96, "comparison_only": 7}, "spot provenance")
    return expected


def project(archive):
    """Recompute local comparisons. Only an explicit set of metadata fields leaves this function."""
    public, hashes, flows, stock = [], {}, {}, defaultdict(dict)
    for series, files in INPUTS.items():
        for key in files:
            path = archive / key
            hashes[key] = sha(path)
            for r in read(path):
                d, field = r["date"], r["metric"]
                status = r.get("status") or r.get("quality") or r["month_check"]
                src = r.get("source") or "Mysteel"
                v = Decimal(r.get("value") or r["mysteel_t"])
                require(v.is_finite() and v > 0, "invalid quantity")
                if series == "trade":
                    flows[d, field] = v
                if series == "trade_check":
                    step = r.get("display_step_t") or r.get("precision_t")
                    step = Decimal(step) if step else Decimal(1).scaleb(v.as_tuple().exponent)
                    status = "compatible" if abs(v - flows[d, field])*2 <= 1+step else "conflict"
                if series in ("smm", "mysteel"):
                    stock[series, d][field] = v
                if series == "spot":
                    require(v - Decimal(r["lc_close"]) == Decimal(r["basis"]), "spot basis")
                public.append(dict(zip(FIELDS, (series, d, field, src, r["published"], status, r["url"]))))
    for (s, d), part in stock.items():
        total = part["总库存" if s == "mysteel" else "lc_smm_ownership_total"]
        require(sum(part.values()) == 2*total, "inventory sum: " + d)
    public.sort(key=lambda x: tuple(x.values()))
    counts = coverage(public)
    conflicts = [[r["period"], r["field"]] for r in public if r["status"] == "conflict"]
    require(conflicts == [["2025-10", "import"]], "unexpected trade comparison")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(public)
    data = buf.getvalue().encode("utf-8")
    report = dict(rows=counts, trade_conflicts=conflicts, stock_groups_checked=len(stock),
                  input_sha256_lf=hashes, code_sha256_lf=sha(Path(__file__)),
                  index_sha256_lf=hashlib.sha256(data).hexdigest())
    return data, report


def verify():
    report = json.loads(RECEIPT.read_text(encoding="utf-8"))
    require(report["index_sha256_lf"] == sha(INDEX), "index fingerprint")
    require(report["code_sha256_lf"] == sha(Path(__file__)), "code fingerprint")
    rows = read(INDEX)
    require(report["rows"] == coverage(rows), "coverage")
    require(report["trade_conflicts"] == [[x["period"], x["field"]] for x in rows
                                        if x["status"] == "conflict"] == [["2025-10", "import"]],
            "trade flag")
    require(report["stock_groups_checked"] == 38, "stock count")
    return report


def query_un(folder):
    """Optional fresh public Comtrade availability check. Never overwrite archived responses."""
    target = folder.resolve()
    require(target != ROOT and ROOT not in target.parents, "choose a new directory outside this repository")
    target.mkdir(parents=True, exist_ok=False)
    for period in ["2024-12"] + months(2025, 23) + ["2025"]:
        freq = "A" if len(period) == 4 else "M"
        args = dict(period=period.replace("-", ""), reporterCode=156, partnerCode=0, cmdCode=283691,
                    flowCode="M,X", motCode=0, customsCode="C00", partner2Code=0, maxRecords=500)
        url = f"https://comtradeapi.un.org/public/v1/preview/C/{freq}/HS?" + urlencode(args)
        with urlopen(url, timeout=30) as reply:
            raw = reply.read()
        result = json.loads(raw)
        require(not result.get("error") and result["count"] == len(result["data"]), "API error")
        (target / (period + ".json")).write_bytes(raw)
        print(period, result["count"], "records" if result["count"] else "unavailable")
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--archive", type=Path, help="compare an authorized archive with the public receipt")
    group.add_argument("--query-un", type=Path, help="new external folder for live UN responses")
    parser.add_argument("--write", action="store_true", help="build the public index from --archive")
    args = parser.parse_args()
    if args.write and not args.archive:
        parser.error("--write requires --archive")
    if args.query_un:
        query_un(args.query_un)
        return
    if args.archive:
        raw, local = project(args.archive)
        if args.write:
            CAT.mkdir(parents=True, exist_ok=True)
            INDEX.write_bytes(raw)
            RECEIPT.write_bytes((json.dumps(local, indent=2, sort_keys=True) + "\n").encode())
        require(local == verify(), "archive mismatch")
        print("Local comparisons and public index verified.")
    else:
        print(verify()["rows"], "Public metadata only.")


if __name__ == "__main__":
    main()
