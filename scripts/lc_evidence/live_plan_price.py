"""Equal-length pre windows and strictly dated LC returns. No fitting or trading signal."""

from math import log, sqrt
from statistics import fmean

from . import emp_steel_timing as old
from .live_plan_score import subgroup
from .record import close, require


def move(x, y, start, end, n, drift):
    """A missing expected endpoint is never replaced with a different date or maturity."""
    def scaled(a, b):
        return 100*log(b/a)/sqrt(n) if a and b else None
    pre, raw = scaled(y, start), scaled(*end)
    baseline = (100*log(y/x)*sqrt(n)/drift) if y and x else None
    def adjust(v):
        return v-baseline if v is not None and baseline is not None else None
    return dict(pre=pre, raw=raw, drift_component=baseline, pre_net=adjust(pre), net=adjust(raw))


def panel(t, s, event, dates, tenth, raw, drift):
    posted = s["forecast"]
    days = old.bracket(dates, posted)
    require(posted == event["posted"] and old.src.shift(t, 1)[2:].replace("-", "") == event["contract"][2:],
            "Target clock or contract")
    require(days["pre"] == event["pre"] and days["post"] == event["post"] and
            event["tenth"] == tenth["tenth"] and event["contract"] == tenth["contract"], "Day anchors")
    code = event["contract"]
    b, a, d = [dates.index(event[k]) for k in ("pre","post","tenth")]
    require(b < a < d and dates[d] < s["release"][:10], "Report cannot be known at D")
    require(d-a == int(event["full_intervals"]), "Intervals")
    all_rows = []
    flagged = False
    for window, (i, j) in {"around": (b,a), "later": (a,d)}.items():
        h = j-i
        require(b-h-drift >= 0, "Insufficient calendar history")
        clocks = {k: dates[ix] for k,ix in zip(("past","lead","pre","begin","end"),(b-h-drift,b-h,b,i,j))}
        quotes = old.quotes(raw,code,clocks)
        bad = [k for k in clocks if quotes[k+"_ok"] is False]
        if bad:
            flagged = True
        for mark in ("close","settle"):
            x,y,z,u,v = (quotes[k+"_"+mark] for k in clocks)
            start, finish = ("pre","post") if window == "around" else ("post","tenth")
            for label, value in (("pre",z),(start,u),(finish,v)):
                printed = event[label+"_"+mark]
                require((value is None and not printed) or (value is not None and value == float(printed)),
                        "Original time-study endpoints")
            vals = move(x,y,z,(u,v),h,drift)
            all_rows.append(dict(target=t,contract=code,window=window,mark=mark,intervals=h,
                                 **{k+"_day":dt for k,dt in clocks.items()}, bad_slots="|".join(bad),
                                 past_value=x,lead_value=y,pre_value=z,begin_value=u,end_value=v,
                                 **vals))
    for row in all_rows:
        row["clean_quotes"] = int(not flagged)
    return all_rows


def demean(values):
    avg = fmean(values)
    return [v-avg for v in values]


def coefficient(x, y, norm=None):
    if len(x) < 2:
        return None
    a, b = demean(x), demean(y)
    scale = a if norm is None else demean(norm)
    den = sqrt(sum(t*t for t in scale)*sum(t*t for t in b))
    return sum(i*j for i,j in zip(a,b))/den if den else None


def diagnostic(sub, mark, window, series):
    sub = [r for r in sub if r["mark"] == mark and r["window"] == window]
    good = [r for r in sub if r[series] is not None]
    y = [r[series] for r in good]
    x = [r["update_mid"] for r in good]
    v = [r["previous_mid"] for r in good]
    z = [r["combined_mid"] for r in good]
    corr, cx, cv = coefficient(z,y), coefficient(x,y,z), coefficient(v,y,z)
    if corr is not None:
        close(cx+cv,corr)
    drops = [coefficient(x[:i]+x[i+1:], y[:i]+y[i+1:]) for i in range(len(good))]
    defined = [t for t in drops if t is not None]
    return dict(n=len(good), missing=len(sub)-len(good), update=coefficient(x,y),
                previous=coefficient(v,y), combined=corr, part_update=cx, part_previous=cv,
                same=sum(a*b>1e-10 for a,b in zip(x,y)), different=sum(a*b< -1e-10 for a,b in zip(x,y)),
                drop=[min(defined),max(defined)] if defined else None, drop_n=len(defined))


def summarize(data, legs, groups):
    require(len(legs) == 4*len(data), "Two intervals and two marks per forecast")
    require(len({(v["target"],v["window"],v["mark"]) for v in legs}) == len(legs),
            "No duplicate contract/window/mark")
    report = {}
    for name in groups:
        chosen = [dict(**r, **{k:data[r["target"]][k] for k in ("update_mid","previous_mid","combined_mid")})
                  for r in legs if (r["clean_quotes"] if name=="clean_quotes" else subgroup(data[r["target"]],name))]
        report[name] = {window: {mark: {series: diagnostic(chosen,mark,window,series)
                            for series in ("pre","raw","pre_net","net")}
                            for mark in ("close","settle")} for window in ("around","later")}
    return report
