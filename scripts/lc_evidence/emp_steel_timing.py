"""Align Mysteel publication days to the same listed LC maturity. Ex post timing, no estimation."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import date
from itertools import combinations
from math import log
from pathlib import Path

from . import emp_steel_timing_source as src
from .record import VERIFY, digest, fingerprints, finish, private_directory, read, require, rows

ADD = src.REG.with_name("lc_evidence_emp_steel_timing_sensitivity_20261225.json")
EARLIER = VERIFY / "lc_evidence_emp_inputs_notice_20261225.json"
FILES = [*src.FILES, ADD, EARLIER, Path(__file__)]
OUT = VERIFY / src.REG.name


def bracket(dates, stamp):
    """Strict on both sides; never substitute a contract's prior/next available print."""
    day = date.fromisoformat(stamp[:10]).isoformat()
    i, j = bisect_left(dates, day), bisect_right(dates, day)
    return dict(posted=stamp, session_day=int(i < j), pre=dates[i-1] if i else "",
                post=dates[j] if j < len(dates) else "")


def classify(dates, x, y):
    early, late = (x, y) if x["posted"] <= y["posted"] else (y, x)
    a, b, c, d = [r[k] for r in (early, late) for k in ("pre", "post")]
    same = early["posted"][:10] == late["posted"][:10]
    style = "missing"
    gap = shared = None
    if a and b and c and d:
        gap = max(0, dates.index(c)-dates.index(b))
        shared = max(0, dates.index(min(b, d))-dates.index(max(a, c)))
        style = ("same_date" if same else "same_interval" if (a, b) == (c, d) else
                 "overlap" if shared else "touch" if b == c else "separated")
    return dict(first=early["product"] if early["posted"] != late["posted"] else "tie",
                relation=style, shared_returns=shared, full_intervals=gap, strict=int(style == "separated"),
                early_post=b, late_pre=c)


def quotes(raw, code, times):
    """Missing sessions stay missing. Mark, but do not overwrite, anomalous settlement bounds."""
    fields = {}
    for key, d in times.items():
        row = raw[code].get(d)
        c, s, ok = src.ev.lo.quote(row) if row is not None else (None, None, None)
        fields.update({key+"_close": c, key+"_settle": s, key+"_ok": ok})
    return fields


def pair_archives(announced, dates, tenths, raw):
    # All known publication dates are retained. Avoid implying no LFP report outside its file.
    calendar = {(k, t): dict(product=k, target=t, **bracket(dates, stamp)) for (k, t), stamp in announced.items()}
    scopes = []
    for t in src.LC:
        if ("LFP", t) not in calendar:
            continue
        for event in ("forecast", "release"):
            u = t if event == "forecast" else src.shift(t, 1)
            if ("LFP", u) not in calendar:
                continue
            a, b = calendar["LC", u], calendar["LFP", u]
            f = classify(dates, a, b)
            d = tenths[t]["tenth"]
            code = tenths[t]["contract"]
            quote = quotes(raw, code, dict(early=f["early_post"], late=f["late_pre"]))
            middle = {}
            for tag in ("close", "settle"):
                start, end = quote["early_"+tag], quote["late_"+tag]
                middle[tag+"_between"] = log(end/start) if start and end and f["strict"] else None
            shared = None
            if event == "forecast" and a["post"] and b["post"]:
                shared = max(0, dates.index(d)-dates.index(max(a["post"], b["post"])))
            suppressed = max(0, f["full_intervals"] - 2) if f["full_intervals"] is not None else None
            scopes.append(dict(target=t, event=event, contract=code, tenth=d, extra_buffer=suppressed,
                               lc_stamp=a["posted"], lfp_stamp=b["posted"], dual_body=int(t in src.LFP),
                               **f, shared_post_to_tenth=shared, **quote, **middle))
    return calendar, scopes


def trading_steps(cal, dates, tenths, raw):
    """One row per contract and adjacent session shared by either post-announcement window."""
    ledger = []
    for t in src.LFP:
        a, b = cal["LC", t], cal["LFP", t]
        if not (a["post"] and b["post"]):
            continue
        code = tenths[t]["contract"]
        first = dates.index(min(a["post"], b["post"]))
        end = dates.index(tenths[t]["tenth"])
        for i in range(first, end):
            u, v = dates[i:i+2]
            salt, downstream = int(u >= a["post"]), int(u >= b["post"])
            if salt and downstream:
                tag = "shared"
            else:
                other = b if salt else a
                tag = "before_other" if v < other["posted"][:10] else "crosses_other"
            price = quotes(raw, code, dict(start=u, end=v))
            ledger.append(dict(target=t, contract=code, start=u, end=v, lc=salt, lfp=downstream, label=tag,
                               close=returns(price["start_close"], price["end_close"])["ret"],
                               settle=returns(price["start_settle"], price["end_settle"])["ret"],
                               settlement_flag=int(price["start_ok"] is False or price["end_ok"] is False)))
    return ledger


def returns(c, d):
    return dict(level_change=d-c, ret=log(d/c), direction=int(d > c)-int(d < c)) if c and d else dict(
        level_change=None, ret=None, direction=None)


def histories(data, dates, tenths, raw, calendar, scopes):
    lookup = {(r["target"], r["event"]): r for r in scopes}
    events, moves = [], []
    for (product, t), obs in data.items():
        code, day = tenths[t]["contract"], tenths[t]["tenth"]
        for what in ("forecast", "release"):
            forecast = what == "forecast"
            u = t if forecast else src.shift(t, 1)
            r = calendar[product, u]
            require(r["posted"] == obs[what], "One release serves two successive targets")
            pre, post = r["pre"], r["post"]
            seen = r["posted"][:10] < day
            idx = dates.index(day)
            room = idx - dates.index(post) if post and seen else None
            strict = sum(r["posted"][:10] < x < day for x in dates)
            if room is not None:
                require(room == strict, "Closed-session count")
            q = quotes(raw, code, dict(pre=pre, post=post, tenth=day))
            group = lookup.get((t, what))
            flag = group["relation"] if group else "not_covered"
            key = dict(product=product, target=t, event=what, direct=obs["direct"],
                       dual_body=int(t in src.LFP), overlap=flag, strict=int(t in src.LFP and flag == "separated"))
            own = obs["plan_basis" if forecast else "actual_basis"]
            tied = int(t in src.LFP and group is not None and (group["shared_returns"] or 0) > 0)
            events.append(dict(**key, basis=own, posted=r["posted"], contract=code, pre=pre, post=post, tenth=day,
                               visible=int(seen), same_day=int(r["posted"][:10] == day),
                               session_day=r["session_day"], in_target=int(r["posted"][:7] == t),
                               calendar_days=(date.fromisoformat(day)-date.fromisoformat(r["posted"][:10])).days,
                               full_intervals=room, dual_overlap=tied, **q))
            prices = [("span", "pre", "post")]
            if forecast:
                prices.extend([("pre_tenth", "pre", "tenth"), ("post_tenth", "post", "tenth")])
            for window, start, end in prices:
                for field in ("close", "settle"):
                    ordered = window == "span" or (seen and (window == "pre_tenth" or bool(post and post < day)))
                    v = returns(q[start+"_"+field], q[end+"_"+field]) if ordered else returns(None, None)
                    moves.append(dict(**key, window=window, quote=field, **v,
                                      total_sign=obs["total_sign"] if forecast else None,
                                      daily_sign=obs["day_sign"] if forecast else None,
                                      gap_sign=obs["gap_sign"] if not forecast else None))
    return events, moves


def concordance(rows, signal):
    out = Counter()
    for r in rows:
        a, b = r[signal], r["direction"]
        out["missing" if a is None or b is None else "ambiguous" if not a else "unchanged" if not b
            else "like" if a*b > 0 else "opposite"] += 1
    scored = [r for r in rows if r[signal] and r["direction"]]
    return dict(n=len(rows), **{k: out[k] for k in ("like", "opposite", "unchanged", "ambiguous", "missing")},
                signal_up=sum(r[signal] == 1 for r in scored),
                price_up=sum(r["direction"] == 1 for r in scored))


def comparisons(moves):
    results = []
    for product in ("LC", "LFP"):
        whole = [r for r in moves if r["product"] == product]
        groups = ("all", "direct", "dual_body", "strict", "unflagged") if product == "LC" else ("all", "strict")
        for label in groups:
            group = [r for r in whole if label == "all" or r[label]]
            for period in ("forecast", "release"):
                for span in (("span", "pre_tenth", "post_tenth") if period == "forecast" else ("span",)):
                    for field in ("close", "settle"):
                        cut = [r for r in group if (r["event"], r["window"], r["quote"]) == (period, span, field)]
                        for sign in (("total_sign", "daily_sign") if period == "forecast" else ("gap_sign",)):
                            results.append(dict(product=product, sample=label, event=period, window=span,
                                                quote=field, sign=sign, **concordance(cut, sign)))
    return results


def audit(data, events, moves, scopes):
    summary = {}
    for product in ("LC", "LFP"):
        obs = [r for r in data.values() if r["product"] == product]
        group = [r for r in events if r["product"] == product]
        f, a = [[r for r in group if r["event"] == t] for t in ("forecast", "release")]
        spans = [r["full_intervals"] for r in f if r["full_intervals"] is not None]
        pairs = [(r, v) for r, v in combinations(group, 2) if r["posted"] == v["posted"]]
        require(all(s["event"] != t["event"] and s["contract"] != t["contract"] for s, t in pairs),
                "Each shared issue corresponds to distinct target contracts")
        diff = {"total_daily_differ": sum(r["total_sign"] != r["day_sign"] for r in obs)}
        for tag in ("total_sign", "day_sign", "gap_sign"):
            diff[tag] = {str(k): sum(r[tag] == k for r in obs) for k in (-1, 0, 1)}
        stats = []
        for which in ("forecast", "release"):
            for key in (("span", "pre_tenth", "post_tenth") if which == "forecast" else ("span",)):
                sub = [r for r in moves if (r["product"], r["event"], r["window"]) == (product, which, key)]
                match = {(r["target"], r["quote"]): r["direction"] for r in sub}
                distinct = [v["target"] for v in obs
                            if match[v["target"], "close"] is not None and match[v["target"], "settle"] is not None]
                stats.append(dict(event=which, window=key, valid=len(distinct),
                                  differ=sum(match[t, "close"] != match[t, "settle"] for t in distinct)))
        summary[product] = dict(pairs=len(obs), direct=sum(r["direct"] for r in obs),
                                forecast_in_target=sum(r["in_target"] for r in f),
                                actual_in_target=sum(r["in_target"] for r in a),
                                before_tenth=sum(r["visible"] for r in f), actual_before=sum(r["visible"] for r in a),
                                any_same_day=sum(r["same_day"] for r in group),
                                forecast_session=sum(r["session_day"] for r in f),
                                release_session=sum(r["session_day"] for r in a),
                                unique_issues=len({r["posted"] for r in group}), reused=len(pairs),
                                interval_histogram={str(z): spans.count(z) for z in sorted(set(spans))},
                                missing_bars=sum(r[k+"_close"] is None for r in group for k in ("pre", "post", "tenth")),
                                settlement_flags=sum(r[k+"_ok"] is False for r in group for k in ("pre", "post", "tenth")),
                                direct_forecast=sum(r["basis"] != src.LOGIN for r in f),
                                prior_issue_flags=sum(bool(r["flags"]) for r in obs),
                                monthly_checks=diff, mark_comparison=stats)
    overlaps = {}
    for event in ("forecast", "release"):
        dual = [r for r in scopes if r["event"] == event and r["dual_body"]]
        overlaps[event] = dict(n=len(dual), classification=dict(Counter(r["relation"] for r in dual)),
                               first=dict(Counter(r["first"] for r in dual)),
                               intervening=sorted(r["full_intervals"] for r in dual if r["strict"]),
                               extra_buffer=sorted(r["extra_buffer"] for r in dual if r["strict"]),
                               positive_post_overlap=sum((r["shared_post_to_tenth"] or 0) > 0 for r in dual),
                               extended_calendar_only=sum(not r["dual_body"] for r in scopes if r["event"] == event))
    return dict(visibility=summary, paired=overlaps, comparisons=comparisons(moves))


def further(root, events, moves, scopes, dates):
    table = root / "投入预告A/segments.csv"
    archived = {r["month"]: r for r in rows(table, read(EARLIER)["local_sha256"]["segments.csv"])
                if r["rank"] == "10" and r["side"] == "close"}
    checked, flags = 0, set()
    lengths = {}
    for r in events:
        if any(r[k+"_ok"] is False for k in ("pre", "post", "tenth")):
            flags.add((r["product"], r["target"]))
        if r["event"] != "forecast":
            continue
        if r["dual_body"]:
            lengths[r["product"], r["target"]] = r["full_intervals"]
        if r["product"] == "LC" and r["target"] in archived:
            v = archived[r["target"]]
            require([r[k] for k in ("posted", "contract", "pre", "post", "tenth")] ==
                    [v[k] for k in ("stamp", "contract", "L", "R", "current")], "Earlier timing")
            checked += 1
    for r in [*events, *moves]:
        r["unflagged"] = int((r["product"], r["target"]) not in flags)
    covered = [r for r in scopes if r["dual_body"] and r["event"] == "forecast"
               and r["shared_post_to_tenth"] is not None]
    total, shared, same = 0, 0, 0
    unique = set()
    for r in covered:
        z = [lengths[k, r["target"]] for k in ("LC", "LFP")]
        require(None not in z and r["shared_post_to_tenth"] == min(z), "Same maturity, nested post windows")
        total += sum(z)
        shared += min(z)
        same += int(z[0] == z[1])
        last = dates.index(r["tenth"])
        unique.update((r["contract"], d) for d in dates[last-max(z)+1:last+1])
    require(len(unique) == total-shared, "Disjoint target contracts")
    return dict(earlier_forecast=checked, affected_targets=len(flags), post_windows=len(covered),
                full_post_sum=total, duplicate_steps=shared, unique_steps=len(unique), identical_posts=same)


def run(root, out):
    out = private_directory(out)
    require(digest(src.REG, True) == read(ADD)["original_lf"], "Clock definition")
    data, announced = src.surveys(root)
    dates, tenths, raw, repeated = src.market(root)
    cal, scopes = pair_archives(announced, dates, tenths, raw)
    events, moves = histories(data, dates, tenths, raw, cal, scopes)
    checks = further(root, events, moves, scopes, dates)
    ledger = trading_steps(cal, dates, tenths, raw)
    require(len(ledger) == checks["unique_steps"] and
            sum(r["lc"]+r["lfp"] for r in ledger) == checks["full_post_sum"], "Ledger size")
    checks.update(eligible_lc=sum(r["lc"] for r in ledger), eligible_lfp=sum(r["lfp"] for r in ledger),
                  missing_steps=sum(r["close"] is None or r["settle"] is None for r in ledger),
                  flagged_steps=sum(r["settlement_flag"] for r in ledger),
                  distinct_classes=dict(Counter(r["label"] for r in ledger)))
    values = audit(data, events, moves, scopes)
    cert = dict(sha256_lf=fingerprints(FILES), **values, additional=checks, union=len(dates), repeated=repeated,
                series=len(src.ev.OLD+src.ev.ADDED), target_contracts=len(tenths), moves=len(moves),
                roles=len(events), issues=len(cal), supplementary_only=len(cal)-len(data))
    return finish(out, cert, {"surveys.csv": data.values(), "issues.csv": cal.values(), "events.csv": events,
                              "returns.csv": moves, "separation.csv": scopes, "steps.csv": ledger})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.out)
    print(result["roles"], result["moves"], result["paired"])
