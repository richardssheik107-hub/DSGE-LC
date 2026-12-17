"""Retrospective spodumene cost checks on identical dates, without interpolation.

TH denotes the Tonghui analyst table. Book is the purchased-spodumene column
of the industry workbook. Neither supplies a plant's marginal resource cost.
The five-input series remains monthly. Only its SC6 component is reweighted
to the common days for a separate calendar diagnostic.
"""
from collections import defaultdict
from datetime import date
from math import isfinite, log
from pathlib import Path
from statistics import fmean

from .record import VERIFY, close, digest, doc, mapped, measurement, months, read, require, rows

SUP = VERIFY / "lc_evidence_supplement_20261217.json"
BASE = VERIFY / "lc_evidence_phase1_20261217.json"
DATES = months("2022-11", "2025-09")
COSTS = ("sc_cost", "low_mica_cost", "high_mica_cost")


def _growth(end, start, relative_prices):
    """100 times adjacent real natural-log difference in log points."""
    require(all(isfinite(v) and v > 0 for v in (end, start, relative_prices)), "Real growth inputs")
    return 100 * log((end / start) / relative_prices)


def _sign(x):
    # Numerical equality for log changes. The nominal daily gaps use exact comparisons.
    return int(x > 1e-10) - int(x < -1e-10)


def _versions(raw, frozen):
    """Confirm the original all-route rule and flag single-route sensitivity separately."""
    groups = defaultdict(list)
    for r in raw:
        groups[r["day"]].append(r)
    published = mapped(frozen, "day")
    require(set(groups) == set(published), "Source dates changed")
    out = {}
    for day, items in sorted(groups.items()):
        require(date.fromisoformat(day).isoformat() == day and day[:7] in DATES, "Date range")
        v = published[day]
        keys = [x["source"] for x in items]
        require(len(set(keys)) == len(items) == int(v["publications"]) and "|".join(keys) == v["sources"],
                "Repeated or altered source")
        triples = {tuple(int(x[k]) for k in COSTS) for x in items}
        require(all(min(t) > 0 for t in triples), "Nonpositive source cost")
        stable = len(triples) == 1
        require(v["kept_cost_only"] == str(stable), "Changed conflict flag")
        require((tuple(int(v[k]) for k in COSTS) in triples) if stable
                else all(not v[k] for k in COSTS), "Source consolidation")
        sc = [t[0] for t in triples]
        out[day] = dict(stable=stable, sc_agree=min(sc) == max(sc), th_min=min(sc), th_max=max(sc),
                        sources=v["sources"], publications=len(keys))
    return out


def _daily(by_day, market, design):
    """Keep all source dates including conflicts and unmatched dates."""
    out = []
    for day, v in by_day.items():
        q = market.get(day)
        has_market = bool(q and all(q[k] for k in ("sc_cost", "P", "sc6_usd", "cny_per_usd", "sc6_cny")))
        use = v["stable"] and has_market
        row = dict(day=day, month=day[:7], **v, market=has_market, matched=use,
                   th=v["th_min"] if v["stable"] else None, book=None, spot=None, ore=None,
                   spot_less_th=None, spot_less_book=None, opposite=None,
                   opposite_every_version=None, opposite_some_version=None)
        if has_market:
            s, c, ore = float(q["P"]), float(q["sc_cost"]), design * float(q["sc6_cny"])
            require(all(isfinite(x) and x > 0 for x in (s, c, ore)), "Invalid daily input")
            close(float(q["sc6_usd"]) * float(q["cny_per_usd"]), float(q["sc6_cny"]))
            flipped = [(s-c)*(s-v[key]) < 0 for key in ("th_min", "th_max")]
            row.update(book=c, spot=s, ore=ore, spot_less_book=s-c,
                       opposite_every_version=all(flipped), opposite_some_version=any(flipped))
            if use:
                row.update(spot_less_th=s-row["th"], opposite=flipped[0])
        out.append(row)
    return out


def _levels(market, daily, panel, old, design, mask):
    counts = []
    for m in DATES:
        r = panel[m]
        # Compare against the full local quote calendar, never calendar days.
        ref = [q for day, q in market.items() if day[:7] == m and q["P"] and q["sc_cost"] and q["sc6_cny"]]
        require(len(ref) == int(old[m]["P_n"]) == int(old[m]["quote_days"]), "Reference coverage")
        book = fmean(float(x["sc_cost"]) for x in ref)
        ore = design * fmean(float(x["sc6_cny"]) for x in ref)
        spot = fmean(float(x["P"]) for x in ref)
        close(book, float(old[m]["sc_cost"]))
        close(ore, float(r["ore"]))
        close(spot, float(r["monthly_spot"]))
        cpi = float(r["cpi"])
        five = float(r["cost"]) if r["cost"] else None
        if five is not None:
            close(five, ore + sum(float(r[k]) for k in ("acid", "ash", "naoh", "power")))
            close(five / cpi, float(r["real_cost"]))
        all_days = [x for x in daily if x["month"] == m]
        matched = [x for x in all_days if x["matched"]]
        envelope = [x for x in all_days if x["market"]]
        summary = dict(month=m, cpi=cpi, quote_days=len(ref), th_dates=len(all_days),
                       retained_days=sum(x["stable"] for x in all_days), matched_days=len(matched),
                       conflicts=sum(not x["stable"] for x in all_days), comparison_days=len(envelope),
                       all_local_dates=len(matched) == len(ref), in_common_17=mask[m]["through_3"] == "True",
                       full_spot=spot, full_book=book, full_ore=ore, full_five=five,
                       th=None, book=None, spot=None, ore=None, five_ore_reweighted=None,
                       th_min=None, th_max=None, opposite_days=None, mean_gap_opposite=None)
        if matched:
            summary.update({k: fmean(x[k] for x in matched) for k in ("th","book","spot","ore")})
            summary["opposite_days"] = sum(x["opposite"] for x in matched)
            p = summary["spot"]
            summary["mean_gap_opposite"] = (p-summary["book"])*(p-summary["th"]) < 0
            if five is not None:
                summary["five_ore_reweighted"] = five - ore + summary["ore"]
        if envelope:
            summary.update({k:fmean(x[k] for x in envelope) for k in ("th_min","th_max")})
        counts.append(summary)
    return counts


def _pairs(levels):
    """No linking across a gap. Calendar and non-calendar differences are additive."""
    pairs = []
    for a, b in zip(levels, levels[1:]):
        if (len(months(a["month"], b["month"])) != 2 or
                not (a["matched_days"] and b["matched_days"] and a["full_five"] and b["full_five"])):
            continue
        ratio = b["cpi"]/a["cpi"]
        changes = {k:_growth(b[k], a[k], ratio) for k in (
            "th", "book", "spot", "ore", "five_ore_reweighted", "full_book", "full_spot", "full_ore", "full_five")}
        # On days with any positive reported version, vary both endpoints adversarially.
        # This outer envelope is not a confidence interval or a coherent single vintage.
        low = _growth(b["th_min"], a["th_max"], ratio)
        high = _growth(b["th_max"], a["th_min"], ratio)
        require(low <= high, "Version bounds")
        d = changes
        gap = d["th"] - d["full_five"]
        mix = d["five_ore_reweighted"] - d["full_five"]
        beyond = d["th"] - d["five_ore_reweighted"]
        close(gap, mix+beyond)
        signs = [_sign(d[k]) for k in ("th", "book", "ore", "full_five", "five_ore_reweighted")]
        complete = a["all_local_dates"] and b["all_local_dates"]
        if complete:
            for short, full in [("ore","full_ore"), ("book","full_book"),
                                ("spot","full_spot"), ("five_ore_reweighted","full_five")]:
                close(d[short], d[full])
        pairs.append(dict(month=b["month"], prior=a["month"], n_prior=a["matched_days"],
                          n_current=b["matched_days"], full_calendar=complete, in_common_17=b["in_common_17"],
                          **changes, th_minus_full_five=gap, ore_calendar=mix, remaining_gap=beyond,
                          same_nonzero=len(set(signs)) == 1 and signs[0] != 0,
                          envelope_low=low, envelope_high=high,
                          same_with_versions=_sign(low) == _sign(high) == _sign(d["full_five"]) != 0))
    return pairs


def build(home: Path):
    """Return a public receipt and private CSV rows. No fitted parameters or model changes."""
    folder = Path(home) / "缺口补采_20261217" / "核验表"
    ph = Path(home) / "第一阶段交付_20261217"
    info, first = read(SUP), read(BASE)
    require(digest(SUP, True) == "272953ff62c4988eb75745ac31704ffe6800d89c5714d0b9a80ff253bf5f218c",
            "Frozen supplement changed")
    require(digest(folder/"audit.json") == digest(SUP, True) and digest(ph/"audit.json") ==
            digest(BASE, True) == info["baseline"], "Receipt mismatch")
    catalog = doc("measurement")
    require(first["sha256_lf"]["docs/validation/"+catalog.name] == digest(catalog, True), "Measurement hashes")

    def load(name):
        return rows(folder/name, info["local_sha256"][name])

    def first_table(name):
        return mapped(rows(ph/name, first["local_sha256"][name]), "month")

    raw = load("三工艺成本原列.csv")
    source = _versions(raw, load("三工艺成本按日.csv"))
    require(len(raw) == info["cost_vintages"] and len(source) == info["cost_distinct_days"] and
            sum(x["stable"] for x in source.values()) == info["valid_cost_only_days"], "Supplement coverage")
    design_row = mapped(measurement(home, "安居投入.csv"), "item")["矿石干重"]
    require(design_row["source"] == "TQ_EIA", "Unexpected design")
    design = float(design_row["annual_qty"]) / float(design_row["annual_product_t"])
    close(design, float(design_row["qty_per_t"]))
    quotes = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    market = {k:v for k,v in quotes.items() if k[:7] in DATES}
    daily = _daily(source, market, design)
    old = mapped(measurement(home, "联合观察月表.csv"), "month")
    levels = _levels(market, daily, first_table("联合观察.csv"), old, design, first_table("工艺与投入窗口.csv"))
    pairs = _pairs(levels)
    keep = [r for r in daily if r["matched"]]
    extra = [r for r in daily if r["market"]]
    good = [r for r in levels if r["matched_days"]]
    require(len(keep) == sum(r["matched_days"] for r in levels), "Month count")
    require(pairs, "No matched changes")
    summary = dict(
        version_rows=len(raw), report_days=len(source), retained_days=sum(r["stable"] for r in daily),
        disputed_trios=sum(not r["stable"] for r in daily), disputed_sc=sum(not r["sc_agree"] for r in daily),
        unmatched_retained=sum(r["stable"] and not r["market"] for r in daily), matched=len(keep),
        same_cost=sum(r["th"]==r["book"] for r in keep),
        zero_gap=sum(r["spot"] in (r["book"], r["th"]) for r in keep),
        opposite_gap=sum(r["opposite"] for r in keep),
        opposite_th_negative=sum(r["opposite"] and r["spot_less_th"] < 0 for r in keep),
        opposite_book_negative=sum(r["opposite"] and r["spot_less_book"] < 0 for r in keep),
        including_disputed=dict(matched=len(extra), opposite_min=sum(r["opposite_every_version"] for r in extra),
                                opposite_max=sum(r["opposite_some_version"] for r in extra)),
        months=len(good), opposite_monthly_means=sum(r["mean_gap_opposite"] for r in good),
        coverage=[{k:x[k] for k in ("month","matched_days","quote_days","opposite_days","all_local_dates")}
                  for x in good],
        adjacent=len(pairs), adjacent_in_common_17=sum(x["in_common_17"] for x in pairs),
        full_pairs=[x["month"] for x in pairs if x["full_calendar"]],
        concordant=sum(x["same_nonzero"] for x in pairs),
        th_up=sum(_sign(x["th"]) == 1 for x in pairs), th_down=sum(_sign(x["th"]) == -1 for x in pairs),
        th_vs_full_five_robust=sum(x["same_with_versions"] for x in pairs),
        max_abs_th_minus_five_log_points=max(abs(x["th_minus_full_five"]) for x in pairs),
        max_abs_th_minus_same_days_book_log_points=max(abs(x["th"]-x["book"]) for x in pairs),
        units="Nominal CNY/t LC levels. Changes are 100 times CPI-deflated log differences.",
        scope="Same-day spot less each analyst cost is a diagnostic, not realized profit. "
              "The engineering basket omits gas, wages, fees and other inputs. Only ore is reweighted. "
              "Shared sources, contract dates, taxes, grade and coverage limit comparisons. "
              "No real-time, causal, structural or plant-level cost inference.")
    return summary, {"成本代理逐日.csv":daily, "成本代理覆盖.csv":levels, "成本代理跨月.csv":pairs}
