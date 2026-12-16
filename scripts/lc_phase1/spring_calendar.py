"""National Bureau of Statistics holiday non-releases. Keep the strict vintage immutable.

All direct public values are tenths of yuan per tonne. The two following-release
fields are used only to reconstruct a separate proxy, with a later release date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path

from release_clock import (
    ROOT,
    calendar,
    coverage,
    ensure,
    load,
    month_end,
    read_csv,
    save_csv,
)

REGISTRY = ROOT / "references/lc_phase1_spring_20261216.json"
SOURCE = ROOT / "references/lc_phase1_sources_20261216.csv"
REPORT = ROOT / "docs/validation/lc_phase1_spring_20261216.json"
SCHEDULE = ROOT / "docs/validation/lc_phase1_spring_schedule_20261216.csv"
QUOTE = ROOT / "docs/validation/lc_phase1_spring_quotes_20261216.csv"
COSTS = {"acid": F("2.68"), "naoh": F("0.48")}
TAGS = {"acid": "硫酸（98%）", "naoh": "烧碱（液碱，32%）"}
GAPS = {"issue_2023-01_3": "calendar23", "issue_2024-02_2": "calendar24", "issue_2025-01_3": "calendar25"}
FIELDS = ("P", "QU", "M", "relative_PM", "PQUM", "PQUM_route")
WINDOW = ("2022-11", "2025-09")


def key_text(ref):
    return f"{ref[6:10]}年{int(ref[11:13])}月{'上中下'[int(ref[-1]) - 1]}旬"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def mapping(record):
    # Preserve the chronological positions, including every non-release.
    return {f"issue_{m['month']}_{i}": v for m in record["months"] for i, v in enumerate(m["dekads"], 1)}


def schedule(source=None):
    """Duplicate only the availability metadata. No suppressed date is assigned to month end."""
    original = load() if source is None else source
    extended = deepcopy(original)
    stamps = mapping(original)
    ensure(
        len(stamps) == 105 and {k for k, v in stamps.items() if not v} == set(GAPS), "Holiday set changed"
    )
    keys = list(stamps)
    for ref in GAPS:
        i = keys.index(ref)
        following = stamps[keys[i + 1]]
        ensure(following and following > month_end(ref[6:13]).isoformat(), "Backdated release")
        extended["months"][i // 3]["dekads"][i % 3] = following
    return extended


def clean(t):
    return re.sub(r"\s", "", t.get_text()).replace("％", "%").replace("－", "-").replace("−", "-")


def raw_page(folder, meta):
    from bs4 import BeautifulSoup

    file = folder / (meta["key"] + ".html")
    ensure(sha(file) == meta["sha256"] and meta["url"].startswith("https://www.stats.gov.cn/"), file.name)
    return BeautifulSoup(file.read_bytes().decode("utf8"), "lxml")


def verify_cancellations(folder, registry):
    for key, meta in registry["sources"].items():
        page = raw_page(folder, meta)
        s = clean(page.body)
        ensure(meta["status"] == 200 and meta["title"] == clean(page.title), "Source title")
        ensure(meta["record_day"] in s.replace("/", "-"), "Consultation date or calendar document date")
        if key == "answer24":
            ensure(
                "国家统计局城市社会经济调查司" in s and "推算2月中旬" in s and "取消发布" in s,
                "Agency guidance",
            )
        else:
            ref = next(k for k, v in GAPS.items() if v == key)
            month = key_text(ref).split("年")[1]
            ensure(re.search(month + r".{0,12}流通领域生产资料价格旬报因春节.{0,12}取消发布", s), key)


def read_official(folder):
    """Independent extraction from every retained official HTML table."""
    stamps = mapping(load())
    sources = {r["key"]: r for r in read_csv(SOURCE)}
    records = []
    ladder = list(stamps)
    for i, (key, dt) in enumerate(stamps.items()):
        if not dt:
            continue
        meta = sources[key]
        page = raw_page(folder, meta)
        text = clean(page.body)
        ensure(key_text(key) + "流通领域重要生产资料市场价格变动情况" in clean(page.title), key)
        ensure(re.findall(r"20\d\d[/-]\d\d[/-]\d\d", text)[0].replace("/", "-") == dt, key)
        prev = ladder[i - 1] if i else "issue_2022-10_3"
        ensure("上期为" + key_text(prev) in text, prev)
        found = {}
        for tr in page.select("tr"):
            cells = [clean(c) for c in tr.find_all(["td", "th"], recursive=False)]
            if len(cells) != 5 or cells[1] != "吨":
                continue
            for k, tag in TAGS.items():
                if cells[0].replace(")", "）") != tag:
                    continue
                values = [v.replace(",", "") for v in cells[2:]]
                ensure(all(re.fullmatch(r"-?\d+(\.\d)?", v) for v in values), values)
                ensure(k not in found or found[k] == values, "Conflicting duplicate table")
                found[k] = values
        ensure(set(found) == set(TAGS), (key, found))
        for item, (value, change, pct) in found.items():
            records.append(
                {
                    "ref": key,
                    "release": dt,
                    "previous": prev,
                    "item": item,
                    "price_cny_t": value,
                    "change_cny_t": change,
                    "pct": pct,
                }
            )
    return records


def inverse(value, delta, rate):
    """Closed outer intervals. Primary bound uses only the two nominal fields.

    A narrower diagnostic assumes all three numbers refer to the same unrounded
    level and change. For prior x>0, max(d_l,p_l-x,r_l x) <= min(d_h,p_h-x,r_h x).
    Check all nine pairs of affine functions exactly, allowing ties at both ends.
    """
    v, d, r = map(F, (value, delta, rate))
    h = F(1, 20)
    ensure(all((u * 10).denominator == 1 for u in (v, d, r)), "Unexpected reporting precision")
    q = v - d
    ensure(q > 2 * h and v > h and abs(100 * d / q - r) <= h, "Invalid sign, level or reported percent")
    lo, hi = q - 2 * h, q + 2 * h
    lower = ((0, d - h), (-1, v - h), ((r - h) / 100, 0))
    upper = ((0, d + h), (-1, v + h), ((r + h) / 100, 0))
    for a, b in lower:
        for c, e in upper:
            if a > c:
                hi = min(hi, F(e - b) / F(a - c))
            elif a < c:
                lo = max(lo, F(e - b) / F(a - c))
            else:
                ensure(b <= e, "Inconsistent report")
    ensure(lo <= q <= hi, "Joint reporting bounds")
    return q, q - 2 * h, q + 2 * h, lo, hi


def public_quotes():
    raw = read_csv(QUOTE)
    idx = load()
    days = mapping(idx)
    links = {r["key"]: r for r in read_csv(SOURCE)}
    quotes = {}
    direct = {}
    cases = []
    matches = 0
    keys = list(days)
    for row in raw:
        k, item = row["ref"], row["item"]
        ensure(k in links and item in COSTS and row["release"] == days[k] and days[k], k)
        ensure(links[k]["url"].startswith("https://www.stats.gov.cn/"), "NBS link")
        ensure((k, item) not in quotes, "Duplicate quote")
        direct[k, item] = quotes[k, item] = F(row["price_cny_t"])
    ensure(set(quotes) == {(k, v) for k in days if days[k] for v in COSTS}, "Incomplete pages")
    for row in raw:
        k, item, prev = row["ref"], row["item"], row["previous"]
        i = keys.index(k)
        q, l, u, jl, ju = inverse(row["price_cny_t"], row["change_cny_t"], row["pct"])
        if not i:
            ensure(prev == "issue_2022-10_3", "Initial quote")
            continue
        ensure(prev == keys[i - 1], "Non-adjacent")
        if prev not in GAPS:
            ensure(direct[prev, item] == q, (prev, k, item))
            matches += 1
        else:
            quotes[prev, item] = q
            cases.append(
                {
                    "cancelled": prev,
                    "calendar": GAPS[prev],
                    "item": item,
                    "explicit_advice": prev == "issue_2024-02_2",
                    "following": k,
                    "available": days[k],
                    "price_cny_t": float(q),
                    "outer_low": float(l),
                    "outer_high": float(u),
                    "joint_low": float(jl),
                    "joint_high": float(ju),
                    "url": links[k]["url"],
                }
            )
    ensure(
        len(raw) == 204 and matches == 196 and len(cases) == 6 and len(quotes) == 210, "Incomplete inversion"
    )
    # Only uncertainty incremental to using next-release arithmetic, holding
    # all other reported quotes fixed. This excludes proxy error and market basis.
    months = []
    for meta in idx["months"]:
        m = meta["month"]
        refs = [f"issue_{m}_{i}" for i in (1, 2, 3)]
        gap = [r for r in refs if not days[r]]
        point = {v: sum(quotes[r, v] for r in refs) / 3 for v in COSTS}
        aux = sum(COSTS[v] * point[v] for v in COSTS)
        width = sum(COSTS.values()) * len(gap) / 30
        months.append(
            {
                "month": m,
                "missing": ",".join(gap),
                "mean_acid": float(point["acid"]),
                "mean_naoh": float(point["naoh"]),
                "aux_cny_t": float(aux),
                "max_incremental_rounding_cny_t": float(width),
                "direct_aux_cny_t": None if gap else float(aux),
            }
        )
    return matches, cases, months


def date_audit():
    record = load()
    alt = schedule(record)
    ensure(mapping(record) == mapping(load()), "Mutated publication dates")
    summary = []
    dates = []
    for hold in (0, 7):
        baseline = calendar(record, hold)
        extended = calendar(alt, hold)
        for a, b in zip(baseline, extended, strict=True):
            d = {"month": a["month"], "report_hold_days": hold, "end": a["end"].isoformat()}
            for k in ("P", "QU", "QU_route", "Q_late"):
                ensure(a[k] == b[k], f"Unexpected change to {k}")
            for k in ("complete", *FIELDS):
                if a[k]:
                    ensure(a[k] == b[k], "Revised observed date")
                for label, row in (("published", a), ("supplement", b)):
                    d[label + "_" + k] = row[k].isoformat() if row[k] else ""
            d["changed_M"] = int(a["M"] != b["M"])
            d["changed_joint"] = int(a["PQUM"] != b["PQUM"])
            dates.append(d)
        for name, source in (("published", baseline), ("supplement", extended)):
            for item in coverage(source, hold):
                if item["field"] in FIELDS:
                    summary.append(dict(series=name, **item))
    ensure(len(dates) == 70, "Dates")
    return summary, dates


def local_check(home):
    """Reconcile prior licensed outputs with public auxiliaries; no local levels in the public result."""
    import pandas as pd
    from verify_release import validate

    validate(home)
    src = home / "经营成本核对"
    notes = home / "春节停发核验" / "原件"
    registry = json.loads(REGISTRY.read_text(encoding="utf8"))
    verify_cancellations(notes, registry)
    ensure(read_official(home / "来源原件" / "国家统计局旬报") == read_csv(QUOTE), "Raw NBS rows")
    _, _, monthly = public_quotes()
    table = pd.read_csv(src / "联合观察月表.csv").set_index("month")
    earlier = pd.read_csv(src / "辅料发布时点.csv").set_index("month")
    ensure(table.index.tolist() == earlier.index.tolist() == [m["month"] for m in monthly], "Order")
    dates = calendar(schedule())
    out = []
    for i, (item, dt) in enumerate(zip(monthly, dates, strict=True)):
        m = item["month"]
        raw = table.loc[m]
        val = float(raw.ore_dry + item["aux_cny_t"])
        ensure(abs(val - earlier.at[m, "implied_case"]) < 1e-6, "Separate cost reconstruction")
        ensure(dt["complete"].isoformat() == earlier.at[m, "implied_available"], "Date mismatch")
        ensure(pd.isna(raw.basket) == bool(item["missing"]), "Strict missingness")
        if not item["missing"]:
            ensure(abs(val - raw.basket) < 1e-6, "Previously published level changed")
        inc = item["max_incremental_rounding_cny_t"]
        real = val / raw.cpi
        low = (val - inc) / raw.cpi
        high = (val + inc) / raw.cpi
        change, lo, hi = None, None, None
        if i:
            previous = out[-1]
            change = math.log(real / previous["supplement_cpi"])
            lo = math.log(low / previous["high_cpi"])
            hi = math.log(high / previous["low_cpi"])
            ensure(lo <= change <= hi, "Interval order")
        strict = pd.notna(raw.dlog_basket)
        valid = all(pd.notna(raw[k]) for k in ("dlog_P", "dlog_Q_same", "dlog_U_same"))
        ensure(valid == bool(dt["PQUM"]), "Actual QU support differs from schedule")
        if strict:
            ensure(abs(change - raw.dlog_basket) < 1e-11, "Revised old log change")
        out.append(
            {
                "month": m,
                "release_aux": dt["complete"],
                "release_m_change": dt["M"],
                "joint_archive_date": dt["PQUM"],
                "basis_date": raw.basis_date,
                "inferred_level": int(bool(item["missing"])),
                "inferred_change": int(i > 0 and not strict),
                "published_cny_t": raw.basket,
                "supplement_cny_t": val,
                "supplement_cpi": real,
                "low_cpi": low,
                "high_cpi": high,
                "published_dlog": raw.dlog_basket,
                "supplement_dlog": change,
                "low_dlog": lo,
                "high_dlog": hi,
                "published_joint": int(raw.PQUM_same_report),
                "supplement_joint": int(valid),
                "published_joint_basis": int(raw.PQUMB),
                "supplement_joint_basis": int(valid and pd.notna(raw.basis_log)),
            }
        )
    result = pd.DataFrame(out)
    counts = {
        k: int(result[k].sum())
        for k in (
            "inferred_level",
            "inferred_change",
            "published_joint",
            "supplement_joint",
            "published_joint_basis",
            "supplement_joint_basis",
        )
    }
    counts["unchanged_strict_levels"] = int(result.published_cny_t.count())
    counts["unchanged_strict_changes"] = int(result.published_dlog.count())
    counts["observed_page_pairs"] = 196
    counts["new_source_documents"] = 4
    counts["all_inferred_changes_sign_robust_to_incremental_rounding"] = bool(
        (
            result.loc[result.inferred_change == 1, "low_dlog"]
            * result.loc[result.inferred_change == 1, "high_dlog"]
            > 0
        ).all()
    )
    return result, counts


def provenance():
    here = Path(__file__).resolve()
    files = [
        REGISTRY,
        SOURCE,
        QUOTE,
        SCHEDULE,
        here,
        here.with_name("release_clock.py"),
        ROOT / "references/lc_phase1_calendar_20261216.json",
        ROOT / "docs/validation/lc_phase1_measurement_20261216.json",
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def verify(out=None, home=None):
    meta = json.loads(REPORT.read_text(encoding="utf8"))
    ensure(provenance() == meta["sha256_lf"], "Input mismatch")
    checks, cases, months = public_quotes()
    totals, dates = date_audit()
    ensure(checks == meta["matched_prices"] and cases == meta["derived_only"], "Derived price mismatch")
    ensure(totals == meta["coverage"], "Coverage mismatch")
    normalized = [{k: str(v) for k, v in r.items()} for r in dates]
    ensure(normalized == read_csv(SCHEDULE), "Schedule differs")
    private = None
    if home:
        private, result = local_check(home)
        ensure(result == meta["local_counts"], "Local counts differ")
    if out:
        out.mkdir(parents=True, exist_ok=False)
        save_csv(out / "前后旬核对.csv", cases)
        save_csv(out / "辅料月表.csv", months)
        save_csv(out / "月度可见日期.csv", dates)
        save_csv(out / "发布时差覆盖.csv", totals)
        if private is not None:
            private.to_csv(
                out / "投入代理与变化_仅本地.csv",
                index=False,
                encoding="utf-8-sig",
                lineterminator="\n",
                float_format="%.15g",
            )
    return {
        "official_pages": len(read_csv(QUOTE)) // 2,
        "reverse_checks": checks,
        "derived_only": len(cases),
        "raw_archive_and_private_dates_checked": home is not None,
        "direct_levels": sum(m["direct_aux_cny_t"] is not None for m in months),
        "supplemental_levels": len(months),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--home", type=Path, help="Optional authorized archive and prior local measurement folder"
    )
    parser.add_argument(
        "--out", type=Path, help="New output directory. Use an ignored location for private runs."
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.out, args.home)))
