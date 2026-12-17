"""Audit dated LC releases against frozen retrospective series; no backfilled first levels."""

import calendar
import html
import re
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from .record import digest, doc, mapped, measurement, months, read, require


def _visible(text):
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", text, flags=re.S | re.I)
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", text)).split())


def _number(value):
    return int(value) if value else None


def _step(raw):
    return Fraction(1, 2 * 10 ** len(raw.partition(".")[2]))


def _announcement(text, month):
    """Recover headline rate, printed tonnage and nominal half-steps from frozen SMM HTML."""
    page = _visible(text)
    if month == "2024-08":
        require("Sep 06, 2024 16:28 (GMT+8)" in page, "August brief publication")
        require(re.search(r"output of lithium carbonate in August.{0,60}decrease of 6% month-on-month"
                          r" and an increase of 36% year-on-year", page), "August brief scope")
        return "2024-09-06 16:28", None, None, Fraction(-6), Fraction(1, 2)
    stamp = re.search(r"20\d\d-\d\d-\d\d \d\d:\d\d", page)
    clean = re.sub(r"\s|(?<=\d),(?=\d)", "", page)
    title = r"碳酸锂(?:据SMM.{2,4})?(?:" + month[:4] + "年)?" + str(int(month[-2:])) + "月"
    pattern = title + r"([^。；]{0,95}?)环比(上升|增长|增加|减少|下降|下滑|下跌|[+-])?(\d+(?:\.\d+)?)%"
    item = re.search(pattern, clean)
    require(stamp and item and "预计" not in item[1], f"Missing actual headline {month}")
    value = re.search(r"碳酸锂(?:总)?产量(?:（包含回收）)?(?:约|为)?(\d+(?:\.\d+)?)(万?吨)", item[1])
    amount = half = None
    if value:
        scale = 10000 if value[2] == "万吨" else 1
        amount, half = Fraction(value[1]) * scale, _step(value[1]) * scale
        require(amount.denominator == 1, "Expected integer tonnes")
        amount = int(amount)
    direction = -1 if item[2] in ("减少", "下降", "下滑", "下跌", "-") else 1
    return stamp[0], amount, half, direction * Fraction(item[3]), _step(item[3])


def _raw(home, metadata):
    path = (home / metadata["path"]).resolve()
    require(path.is_relative_to(home.resolve()), "Source path outside input directory")
    require(metadata["url"].startswith("https://") and digest(path) == metadata["sha256"],
            "Missing source URL or archived byte mismatch")
    return path


def _base_interval(level, step, rate, half):
    """Closed bounds for the denominator implied by rounded level and growth, not estimates."""
    require(level > step >= 0 and rate - half > -100 and half >= 0, "Invalid rounding range")
    return ((level - step) * 100 / (100 + rate + half),
            (level + step) * 100 / (100 + rate - half))


def _outside(bounds, value, half):
    return value + half < bounds[0] or value - half > bounds[1]


def _growth(level, base):
    if level is None or base is None:
        return None
    require(level > 0 and base > 0, "Nonpositive output")
    return 100 * Fraction(level - base, base)


def _compare(current, previous):
    rate = Fraction(str(current["first_mom_pct"]))
    half = Fraction(str(current["rate_half_pp"]))
    for name in ("book", "case", "first_pair", "later"):
        k = ("first" if name == "first_pair" else name) + "_t"
        growth = _growth(current[k], previous.get(k))
        current[name + "_mom_pct"] = None if growth is None else float(growth)
        current[name + "_rate_gap"] = None if growth is None else abs(growth - rate) > half
    book, case = current["book_mom_pct"], current["case_mom_pct"]
    current["book_case_flip"] = None if book is None else book * case < 0
    current["base_only_flip"] = (bool(current["book_case_flip"]) and
                                 current["book_t"] == current["case_t"] and
                                 previous["book_t"] != previous["case_t"])
    current["implied_base_low_t"] = current["implied_base_high_t"] = None
    current["implied_base_conflict"] = current["prior_later_fits"] = None
    if current["first_t"] is not None and previous.get("first_t") is not None:
        bounds = _base_interval(current["first_t"], Fraction(str(current["level_half_t"])), rate, half)
        current["implied_base_low_t"], current["implied_base_high_t"] = map(float, bounds)
        current["implied_base_conflict"] = _outside(bounds, previous["first_t"],
                                                    Fraction(str(previous["level_half_t"])))
        current["prior_later_fits"] = not _outside(bounds, previous["later_t"], 0)


def _get_release(home, index, aug, row, cumulative):
    month = row["month"]
    if month == "2024-08":
        require(not row["key"] and aug["origin_t"] is None, "Preserve missing August level")
        source = dict(aug, path="补充核验/SMM_202408_brief.html")
        key = "SMM_202408_brief"
    else:
        key, source = row["key"], index[row["key"]]
        require((row["sha256"], row["url"]) == (source["sha256"], source["url"]), key)
    raw = _raw(home, source).read_text(encoding="utf-8-sig")
    stamp, amount, half, rate, dr = _announcement(raw, month)
    require(amount == _number(row["origin_t"]), "Headline volume")
    if key == "SMM_202408_brief":
        require(stamp[:10] == aug["date"] and rate == aug["origin_mom_pct"], "Brief rate")
    else:
        require(stamp == row["date"] and rate == Fraction(row["origin_change_pct"]), "Headline and date")
        require(dr == Fraction(1, 2 * 10 ** int(row["pct_digits"])), "Rate precision")
        require(half == (Fraction(row["nominal_half_step_t"]) if amount else None), "Tonnage precision")
    ytd = None
    if month in cumulative:
        c = cumulative[month]
        ytd = int(c["actual"])
        clean = re.sub(r"\s|(?<=\d),(?=\d)", "", _visible(raw))
        require(c["published"] == stamp and c["key"] == key and
                f"国内碳酸锂累计产量{ytd}吨" in clean, "Cumulative release")
        if month == "2024-05":
            require(re.search(r"预期6月的中国碳酸锂产量为\d+万吨", clean), "Keep anomalous forecast separate")
    date = datetime.strptime(stamp, "%Y-%m-%d %H:%M").date()
    require(date.strftime("%Y-%m") >= month, "Release before reference month")
    end = calendar.monthrange(int(month[:4]), int(month[5:]))[1]
    return dict(month=month, source_key=key, source_url=source["url"], source_sha256=source["sha256"],
                published_at=stamp, early_or_same_day=stamp[:10] <= f"{month}-{end:02}",
                first_t=amount, level_half_t=None if half is None else float(half),
                first_mom_pct=float(rate), rate_half_pp=float(dr), ytd_t=ytd)


def _summary(rows, n_pdf):
    def selected(key):
        return [t["month"] for t in rows if t[key]]

    return {
        "months": len(rows), "first_levels": len(selected("first_t")),
        "first_rates": sum(t["first_mom_pct"] is not None for t in rows),
        "first_level_pairs": sum(t["first_pair_mom_pct"] is not None for t in rows),
        "level_missing": sum(t["first_t"] is None for t in rows),
        "month_end_or_earlier": selected("early_or_same_day"),
        "supplemental_brief_months": [t["month"] for t in rows if t["source_key"] == "SMM_202408_brief"],
        "book_case_flip_months": selected("book_case_flip"),
        "denominator_only_flips": selected("base_only_flip"),
        "implied_base_conflicts": selected("implied_base_conflict"),
        "conflicts_compatible_with_prior_later_print": sum(
            bool(t["implied_base_conflict"] and t["prior_later_fits"]) for t in rows),
        "printed_rate_outside_rounding": {
            k: selected(k + "_rate_gap") for k in ("first_pair", "book", "case", "later")
        },
        "first_book_gap_beyond_display": selected("first_book_gap"),
        "first_book_gap_gt_one_tonne_and_display": selected("material_first_book_gap"),
        "later_report_spreads": selected("post_month_dispersion"),
        "pre_close_estimate_matches_book": selected("early_matches_book"),
        "paired_months": sum(t["paired_report_t"] is not None for t in rows),
        "ytd_differences": [t["month"] for t in rows if t["ytd_diff_t"] is not None],
        "html_verified": len(rows), "pdf_sha256_verified": n_pdf,
        "evidence": [
            dict(month=t["month"], url=t["source_url"], timestamp=t["published_at"])
            for t in rows if t["month"] in ("2023-03", "2023-04", "2023-05", "2023-09",
                                              "2024-05", "2024-06", "2024-07", "2024-08")
        ],
        "scope": "Earliest archived reports, not guaranteed first market access. Nominal half-step "
                 "bounds include ties. A compatible denominator is not a dated revision or a correction. "
                 "PDF rows follow the hashed extraction; aggregate data can share a common provider.",
    }


def build(home: Path):
    """Return a public summary and a private, fixed-calendar ledger of separate output vintages."""
    index = mapped(measurement(home, "来源索引.csv"), "key")
    book = mapped(measurement(home, "months_local.csv", "计算结果"), "month")
    versions = mapped(measurement(home, "月报版本核对.csv"), "month")
    pairs = mapped(measurement(home, "开工与产量.csv"), "month")
    cumulative = mapped(measurement(home, "累计校验.csv"), "month")
    aug = read(doc("measurement"))["supplement_2024_08"]
    require(list(versions) == list(pairs) == months("2022-11", "2025-09"), "Vintage calendar")
    require(list(cumulative) == months("2024-05", "2024-07"), "YTD endpoints")
    history = defaultdict(list)
    pdf_keys = {v["wk_key"] for v in versions.values() if v["wk_key"]}
    for t in measurement(home, "开工率版本.csv"):
        require((t["month"] < t["report"][:7]) == (t["final_period"] == "True"), "Report timing")
        history[t["month"]].append(t)
        pdf_keys.add(t["key"])
    for key in sorted(pdf_keys):
        _raw(home, index[key])
    ledger, previous = [], {}
    totals = defaultdict(int)
    for month, row in versions.items():
        item = _get_release(home, index, aug, row, cumulative)
        post = [x for x in history[month] if x["final_period"] == "True" and x["sc_t"]]
        latest = max(post, key=lambda x: x["report"])
        require((latest["key"], latest["total_t"], latest["report"]) ==
                (row["th_key"], row["th_total"], row["th_date"]), "Latest dated industry table")
        pair = pairs[month]
        require(pair["total_t"] == row["same_report_U_Q"], "Matching utilization table")
        require(int(book[month]["lc_output_total_t"]) == int(row["book_Q"]), "Original workbook")
        primary, case = int(row["book_Q"]), int(row["case_Q"])
        require(case == (int(row["th_total"]) if month == "2024-06" else primary), "Case scope")
        gap = abs(primary - item["first_t"]) if item["first_t"] is not None else None
        item.update(
            book_t=primary, case_t=case, later_t=int(latest["total_t"]),
            later_key=latest["key"], later_report=latest["report"], later_url=index[latest["key"]]["url"],
            wk_t=_number(row["wk_total"]), wk_key=row["wk_key"], wk_page=row["wk_page"],
            wk_url=index[row["wk_key"]]["url"] if row["wk_key"] else "",
            paired_report_t=_number(pair["total_t"]), paired_report_date=pair["report"],
            paired_report_key=pair["key"], paired_report_url=index[pair["key"]]["url"] if pair["key"] else "",
            first_book_gap=None if gap is None else gap > item["level_half_t"],
            material_first_book_gap=None if gap is None else gap > max(1, item["level_half_t"]),
            post_month_dispersion=len({x["total_t"] for x in post}) > 1,
            early_matches_book=any(x["final_period"] == "False" and int(x["total_t"]) == primary
                                   for x in history[month]),
            dated_tables="|".join(f"{x['key']}:{x['report']}:{x['total_t']}" for x in history[month]),
            ytd_diff_t=None,
        )
        for k, volume in [("book", primary), ("case", case)]:
            totals[k, month[:4]] += volume
            if month in cumulative:
                require(totals[k, month[:4]] == int(cumulative[month][k]), "Cumulative sum")
        if item["ytd_t"] is not None:
            require(item["ytd_t"] == totals["case", month[:4]], "Cumulative case reconciliation")
            if previous.get("ytd_t") is not None and previous["month"][:4] == month[:4]:
                item["ytd_diff_t"] = item["ytd_t"] - previous["ytd_t"]
                require(item["ytd_diff_t"] == case == item["first_t"] == item["later_t"] == item["wk_t"],
                        "Release, YTD delta and retrospective levels")
        _compare(item, previous)
        ledger.append(item)
        previous = item
    return _summary(ledger, len(pdf_keys)), ledger
