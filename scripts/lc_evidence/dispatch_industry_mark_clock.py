"""#855. Quote-day sensitivity of the original rolling real futures bound."""
import argparse
from collections import Counter
from datetime import date
from math import log
from pathlib import Path

import numpy as np

from . import (dispatch_forecast_inputs as clock, dispatch_industry_finance as finance,
               dispatch_industry_numeraire as old, dispatch_industry_sequence as sequence,
               dispatch_industry_strip as strip)
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT / "references/lc_evidence_dispatch_industry_mark_clock_20261229.json"
PUBLIC = VERIFY / REG.name
FILES = list(dict.fromkeys([
    *finance.FILES, finance.PUBLIC, *old.FILES, old.PUBLIC, REG,
    Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_industry_mark_clock.py",
]))
BAND = old.BAND
EDGES = ((0, 1, 3), (1, 2, 3), (0, 2, 4))
REJECTED = "rejected"
ADMISSIBLE = "permitted_by_necessary_condition"
UNAVAILABLE = "unavailable"


def signature():
    require(read(REG)["id"] == 855 and BAND == .01, "Frozen #855 registration")
    return sequence.basis.canonical(fingerprints(FILES))


def _edition_file(folder, stem, edition, expected):
    path = folder / f"{stem}{edition}.json"
    require(digest(path) == expected, f"Signed {stem} edition {edition}")
    return read(path)


def actual_forward_quotes(lab, edition="A"):
    """Return signed daily nominal F1/F2/F3, flags, original monthly CPI and target data.

    Levels are keyed by string session rank then month. No daily quote is
    replaced or re-ranked. Call select_quote on a leg to apply mark quality.
    """
    lab = Path(lab).resolve()
    require(edition in ("A", "B") and not lab.is_relative_to(ROOT), "Authorized local edition")
    study = lab.parent.parent
    reg = read(REG)
    cert = read(finance.PUBLIC)
    finance.verify(cert)
    require(cert["private"] == reg["quotes"]["825_levels_private_sha256"], "Frozen #825 nominal strip")
    archive = sequence.basis.folder(lab)
    nominal = _edition_file(archive, "finance", edition, cert["private"])["levels"]
    raw, coverage = strip.inputs(study, edition)
    require(raw == nominal and coverage == cert["coverage"], "Original #825 prices, flags and dates")
    core, _, targets, receipt = clock._market_rows(study, edition)
    _check_levels(nominal, core)
    return {
        "levels": {rank: {r["month"]: r for r in data} for rank, data in nominal.items()},
        "cpi": {m: float(row["cpi"]) for m, row in core.items()},
        "truth": {m: {k: float(targets[m][k]) for k in ("dp", "basis")} for m in sequence.source.DAYS},
        "proof": {"finance_private": cert["private"], "finance_public": digest(finance.PUBLIC),
                  "signed_month_data": receipt},
    }


def _load_paths(lab, edition):
    folder = sequence.basis.folder(lab)
    registered = read(REG)["paths"]
    previous, threshold = read(sequence.PUBLIC), read(old.PUBLIC)
    old.verify(threshold)
    inputs = {
        "sequence_levels": registered["850_levels_sha256"],
        "sequence": registered["850_index_sha256"],
        "numeraire": registered["851_budget_sha256"],
    }
    require(
        (previous["levels"], previous["private"], threshold["private"]) == tuple(inputs.values()),
        "Original history, window index and budget receipts",
    )
    bank, index, baseline = [_edition_file(folder, name, edition, stamp) for name, stamp in inputs.items()]
    paths = {}
    for start, horizon in sequence.calendar().items():
        if horizon != 3:
            continue
        require(start != "2026-03", "Layer two cannot begin three dynamic months")
        key = f"{start}_3"
        forward = np.asarray(bank["levels"][start]["forward"], float)
        require(forward.shape == (index["rows"][key]["n"], 4) and np.isfinite(forward).all()
                and (forward > 0).all(), "All D originally admitted addresses")
        paths[start] = {"levels": np.log(forward[:, 1:]), "baseline": baseline[key]["free"]}
    require(len(paths) == 17, "All and only the existing triple windows")
    return paths, {**inputs, "sequence_public": digest(sequence.PUBLIC),
                   "numeraire_public": digest(old.PUBLIC)}


def _check_levels(market, core):
    tenth = {v["month"]:v for v in market["10"]}
    for m in sequence.source.DAYS:
        row=tenth[m]
        q=core[m]
        require(row["day"]==q["day"] and row["legs"][0]["code"]==q["contract"]
                and float(row["legs"][0]["close"])==float(q["close"]),
                "Same #851 epoch, next contract and close mark")


def select_quote(row, i, kind):
    require(kind in strip.MARKS and i in (0, 1, 2), "Known contract leg and mark")
    leg=row["legs"][i]
    if leg["missing"]:
        return None,"missing"
    if not leg["active"]:
        return None,"inactive"
    if kind=="settle" and not leg["in_range"]:
        return None,"settle_outside_session_range"
    require(float(leg[kind])>0.,"Positive original marks")
    return float(leg[kind]),None


def endpoints(path, observed):
    """Independent three-endpoint rewrite of #851, with no use of spot."""
    scaled=[]
    for i,j,radius in EDGES:
        diff=path[:,j]-path[:,i] - (observed[j]-observed[i])
        scaled.append(np.abs(diff)/radius)
    stack=np.array(scaled)
    budgets=stack.max(0)
    return budgets,stack[:2].max(0)


def decompose(levels, nominal, inflation, kind):
    output=[]
    for i,(a,b) in enumerate(zip(levels,levels[1:])):
        left=a["legs"][1]
        require(left["code"]==b["legs"][0]["code"],"Origin F2 and destination F1 must be the same code")
        old_far,flag=select_quote(a,1,kind)
        days=(date.fromisoformat(b["day"])-date.fromisoformat(a["day"])).days
        cpi=inflation[i+1]-inflation[i]
        row=dict(origin=a["month"],target=b["month"],roll_in_code=left["code"],
                 quote_gap_days=days,neg_log_cpi_growth=-float(cpi),missing_f2=flag,
                 tenor=None,same_code_reprice=None)
        if flag is None:
            term=log(old_far)-nominal[i]
            repriced=nominal[i+1]-log(old_far)
            expect=nominal[i+1]-nominal[i]-cpi
            require(abs(term+repriced-cpi-expect)<=1.e-12,"Telescoping contract changes")
            row.update(tenor=float(term),same_code_reprice=float(repriced),rolling_real=float(expect))
        output.append(row)
    return output


def interval_pass(errors, band):
    """Independent propagated intervals in log quotation discrepancy coordinates."""
    lo = -errors[:, 0] - band
    hi = -errors[:, 0] + band
    ok = np.ones(len(errors), bool)
    for j in range(1, errors.shape[1]):
        lo = np.maximum(lo - band, -errors[:, j] - band)
        hi = np.minimum(hi + band, -errors[:, j] + band)
        ok &= lo <= hi
    return ok


def evaluate_one(d, path, months, quotes, cpi_levels, kind, rank):
    chosen=[quotes[m] for m in months]
    metadata=[dict(month=x["month"],day=x["day"],code=x["legs"][0]["code"],bad=select_quote(x,0,kind)[1])
              for x in chosen]
    flags=[x["bad"] for x in metadata if x["bad"]]
    out = dict(window=d,months=list(months),rank=rank,mark=kind,addresses=len(path),dates=metadata,
               available=not flags)
    if flags:
        return dict(**out,reason=UNAVAILABLE)
    observed=np.log([select_quote(r,0,kind)[0] for r in chosen])
    cpi=np.log([cpi_levels[m] for m in months])
    bound,adjacent=endpoints(path,observed-cpi)
    nominal,_=endpoints(path,observed)
    errors = path - (observed - cpi)
    require(np.array_equal(bound <= BAND, interval_pass(errors, BAND)),
            "Direct endpoint and interval necessary tests agree at the original band")
    index=int(bound.argmin())
    components=decompose(chosen,observed,cpi,kind)
    return dict(
        **out,minimum=float(bound[index]),at_index=index,passed=int((bound<=BAND).sum()),
        passed_adjacent=int((adjacent<=BAND).sum()),
        no_cpi_minimum=float(nominal.min()),no_cpi_passed=int((nominal<=BAND).sum()),
        reason=ADMISSIBLE if bound[index]<=BAND else REJECTED,
        decomposition=components,
        cpi_change=float(cpi[-1]-cpi[0]),
    )


def _decomposition_summary(windows):
    use = [w["decomposition"] for w in windows
           if all(x["missing_f2"] is None for x in w["decomposition"])]
    n = len(use)
    means = {
        key: 1.e4 * float(np.mean([np.mean([abs(edge[key]) for edge in pair]) for pair in use]))
        if n else None for key in ("tenor", "same_code_reprice", "neg_log_cpi_growth")
    }
    return {"windows": n, "mean_absolute_log_times_1e4": means}


def summarize(cells, starts, main):
    original = {m for m in starts if main[m]["reason"]==REJECTED}
    permitted = ADMISSIBLE
    per_protocol={}
    by_window={m:[] for m in starts}
    for rank in strip.RANKS:
        for kind in strip.MARKS:
            label=f"{rank}:{kind}"
            current={r["window"]:r for r in cells if (r["rank"],r["mark"])==(rank,kind)}
            require(set(current)==set(starts),"Original window census in each protocol")
            for w,item in current.items():
                by_window[w].append((label,item["reason"]))
            valid={m:r for m,r in current.items() if r["available"]}
            counts=Counter(x["reason"] for x in current.values())
            per_protocol[label]=dict(
                available=len(valid),rejected=counts[REJECTED],permitted=counts[permitted],
                unavailable=counts[UNAVAILABLE],no_cpi_rejected=sum(r["no_cpi_passed"]==0 for r in valid.values()),
                cpi_classification_changes=sum((r["no_cpi_passed"]==0) != (r["reason"]==REJECTED)
                                               for r in valid.values()),
                once_rejected_now_permitted=sum(m in original and r["reason"]==permitted for m,r in valid.items()),
                newly_rejected=sum(m not in original and r["reason"]==REJECTED for m,r in valid.items()),
                windows_with_two_signed_tenor_edges=sum(
                    all(x["missing_f2"] is None for x in r["decomposition"]) for r in valid.values()),
                median_minimum=float(np.median([r["minimum"] for r in valid.values()])),
                decomposition=_decomposition_summary(tuple(valid.values())),
            )
    ever_permitted={m for m in starts if any(state==permitted for _,state in by_window[m])}
    always_reject={m for m in starts if all(state==REJECTED for _,state in by_window[m])}
    no_seen_permitted=set(starts)-ever_permitted
    return dict(
        window_count=len(starts),per_protocol=per_protocol,
        primary_rejected=len(original),always_rejected=len(always_reject),
        no_permitted_where_observed=len(no_seen_permitted),
        primary_rejects_always_rejected=len(always_reject & original),
        primary_rejects_with_some_permitted_protocol=len(original & ever_permitted),
    ), by_window


def _controls():
    d=np.array([[0.,.03,.06],[0.,.030001,.030001],[0.,.029,.029]])
    observed=np.zeros(3)
    exact,adjacent=endpoints(d,observed)
    require(np.allclose(exact,[.015,.030001/3,.029/3],rtol=0.,atol=1.e-14)
            and exact[0]>BAND and adjacent[0]<=BAND and exact[1]>BAND and exact[2]<=BAND,
            "Synthetic adjacent, endpoint and original band thresholds")


def compute_edition(lab, edition):
    """Run one signed input edition and return private detail plus public aggregates."""
    _controls()
    day = actual_forward_quotes(lab, edition)
    paths, proof = _load_paths(lab, edition)
    dates = sequence.source.DAYS
    starts = list(paths)
    result = []
    for rank in strip.RANKS:
        quotes = day["levels"][str(rank)]
        for start, model in paths.items():
            i = dates.index(start)
            window = dates[i:i+3]
            require(len(window) == 3 and all(strip.src.src.shift(a, 1) == b
                                            for a, b in zip(window, window[1:])),
                    "Consecutive months without filling a gap")
            for mark in strip.MARKS:
                score = evaluate_one(start, model["levels"], window, quotes, day["cpi"], mark, rank)
                result.append(score)
                if (rank, mark) == (10, "close"):
                    baseline = model["baseline"]
                    require(score["available"] and abs(score["minimum"] - baseline) <= 1.e-10
                            and (score["minimum"] <= BAND) == (baseline <= BAND),
                            "Reproduce #851 per-window minima")
                    p = np.cumsum([day["truth"][m]["dp"] for m in window])
                    b = np.asarray([day["truth"][m]["basis"] for m in window])
                    f = np.log([float(quotes[m]["legs"][0]["close"]) / day["cpi"][m] for m in window])
                    require(np.max(np.abs(np.diff(p+b)-np.diff(f))) <= 1.e-10,
                            "Independent nominal and CPI reconstruction agrees with p+b")
    main_day = {r["window"]:r for r in result if (r["rank"], r["mark"]) == (10, "close")}
    summary, comparisons = summarize(result, starts, main_day)
    require(summary["primary_rejected"] == 9 and len(result) == 17 * 20,
            "Primary finding and protocol count")
    return ({"windows": starts, "cells": result, "comparisons": comparisons},
            {"proof": {**day["proof"], **proof}, **summary})


def compute(lab):
    lab = Path(lab).resolve()
    code = signature()
    stages = []
    folder = lab / "夜间_20261229/报价时点"
    for edition in ("A", "B"):
        detail, summary = compute_edition(lab, edition)
        cache = folder / f"逐窗855{edition}.json"
        sequence.basis.seal(cache, detail)
        receipt = {"id": 855, "code": code, "private": digest(cache), **summary}
        sequence.basis.seal(folder / f"汇总855{edition}.json", receipt)
        stages.append(receipt)
    require(stages[0] == stages[1] and signature() == code, "Identical authorizable A and B receipts")
    return stages[0]


def verify(body):
    require(body["id"] == 855 and body["code"] == signature()
            and len(bytes.fromhex(body["private"])) == 32, "Portable source and private data signature")
    legacy = read(old.PUBLIC)
    old.verify(legacy)
    groups = body["per_protocol"]
    n = body["window_count"]
    require(n == legacy["results"]["3"]["n"] == 17
            and set(groups) == {f"{k}:{m}" for k in strip.RANKS for m in strip.MARKS},
            "All previously registered windows for every clock")
    for item in groups.values():
        a, u, r, p = [item[k] for k in ("available", "unavailable", "rejected", "permitted")]
        require(all(type(x) is int and x>=0 for x in (a,u,r,p)) and a+u==n and r+p==a,
                "Quote availability and exhaustive classification")
        require(0 <= item["once_rejected_now_permitted"] <= p
                and 0 <= item["newly_rejected"] <= r
                and abs(item["no_cpi_rejected"] - r) <= item["cpi_classification_changes"] <= a,
                "Report quote and CPI transitions on available windows only")
        d = item["decomposition"]
        require(d["windows"] == item["windows_with_two_signed_tenor_edges"] <= a,
                "Verified same-code futures observations only")
    primary = groups["10:close"]
    require(primary["available"] == n and primary["rejected"] == body["primary_rejected"]
            == n - legacy["results"]["3"]["scores"]["free"]["hit"],
            "Original day-ten close contradiction retained")
    require(0 <= body["primary_rejects_always_rejected"] <= min(body["always_rejected"],primary["rejected"])
            and body["always_rejected"] <= body["no_permitted_where_observed"] <= n
            and body["primary_rejects_always_rejected"] + body["primary_rejects_with_some_permitted_protocol"]
            <= primary["rejected"], "Intersection, missing dates and alternative admissibility")
    return body["primary_rejected"], body["always_rejected"], body["primary_rejects_with_some_permitted_protocol"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(args.lab or not args.publish, "Private dual-source replay required to publish")
    receipt = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(receipt))
    if args.publish:
        sequence.basis.seal(PUBLIC, receipt)
