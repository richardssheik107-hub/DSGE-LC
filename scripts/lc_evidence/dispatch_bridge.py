"""Post-screen falsification. Source-month deletion, margins and conditional E09 accounting."""
from collections import Counter
from statistics import median

from .dispatch import BILLS, GRID, OUT, S, corr, overlap_drop, project_out, ranks, sign
from .record import require


def deletion(data, indices, removed, y):
    # A single-lag comparison uses t,t-1 (Q) and t-1,t-2 (gap). Remove all affected rows.
    ids = indices if removed is None else overlap_drop(indices, [1], removed)
    lag = lambda name: [data[i-1][name] for i in ids]
    x, p = lag("spread"), lag("delta_price")
    c, w = lag("sichuan5"), lag("spot")
    z = [data[i][y] for i in ids]
    pairs = [(sign(u),sign(v)) for u,v in zip(x,z)]
    cond = corr(project_out(c,w),project_out(z,w))[0]
    return dict(outcome=y, removed=GRID[removed] if removed is not None else "none",
                dropped="|".join(GRID[i] for i in indices if i not in ids), n=len(ids),
                r=corr(x,z)[0], rho=corr(ranks(x),ranks(z))[0], slope=corr(x,z)[1],
                same=sum(a*b>0 for a,b in pairs), up=sum(b>0 for a,b in pairs),
                opposite=sum(a*b<0 for a,b in pairs),
                spot_same=sum(sign(a)*sign(b)>0 for a,b in zip(p,z)), partial_cost=cond)


def direction_bound(u0,u1,g0,g1,half):
    """A necessary bound under a monotone load term and U printed in percentage points."""
    require(half>=0, "Half width")
    if abs(u1-u0) < 2*half or u0==u1:
        return None
    return abs(g1-g0) if (u1-u0)*(g1-g0) < 0 else 0.


def static_bridge(data, ids):
    # G_t = P_t - bill_t = nondecreasing function of U_t + remainder R_t.
    # The remainder includes the measurement bridge, equilibrium wedges and dynamics.
    records=[]
    for i in ids:
        old, new = data[i-1],data[i]
        row = dict(month=GRID[i], common=new["common"], selected_switch=new["switch"],
                   util_change_pp=new["util_pct"]-old["util_pct"])
        for k in BILLS[:4]:
            row[k]=direction_bound(old["util_pct"], new["util_pct"], old["level_gap_"+k],
                                   new["level_gap_"+k], S["rounding_pp"])
        row["all_bills_opposite"] = all(row[k] is not None and row[k]>0 for k in BILLS[:4])
        row["least_bound"] = min(row[k] for k in BILLS[:4]) if row["all_bills_opposite"] else None
        records.append(row)
    result = []
    for group,rows in [("available",records),("common",[r for r in records if r["common"]])]:
        usable = [r for r in rows if r["all_bills_opposite"]]
        result.append(dict(group=group, n=len(rows),
                           unresolved=sum(r["sichuan5"] is None for r in rows),
                           opposite={k:sum((r[k] or 0)>0 for r in rows) for k in BILLS[:4]},
                           all_opposite=len(usable), months=[r["month"] for r in usable],
                           median_required_abs_change_10k=median(r["least_bound"] for r in usable) if usable else None))
    return result,records


def build(data):
    main=[i for i,r in enumerate(data) if r["common"]]
    eligible=[i for i,r in enumerate(data) if r["through_0"]]
    touched=sorted({j for i in main for j in (i,i-1,i-2)})
    bymonth=[deletion(data,main,j,y) for j in [None,*touched] for y in OUT]
    reports=[]
    for y in OUT:
        group=[r for r in bymonth if r["outcome"]==y and r["removed"]!="none"]
        lowest=min(group,key=lambda r:r["r"])
        reports.append(dict(outcome=y,source_months=len(group),min=lowest,max_r=max(r["r"] for r in group),
                            ties_or_below_up=sum(r["same"]<=r["up"] for r in group)))
    g=[data[i-1]["spread"] for i in main]
    flips=[i for i in main if sign(data[i-1]["delta_price"])!=sign(data[i-1]["spread"])]
    alt = []
    for k in BILLS[:4]:
        gap = [data[i-1]["level_gap_"+k]-data[i-2]["level_gap_"+k] for i in main]
        for y in (*OUT,"per_day","tonnes"):
            z = [data[i][y] for i in main]
            alt.append(dict(bill=k, outcome=y, same=sum(sign(m)*sign(n)>0 for m,n in zip(gap,z)),
                            r=corr(gap,z)[0], rho=corr(ranks(gap),ranks(z))[0]))
    directions = {y:dict(Counter(f"{sign(data[i-1]['spread'])}/{sign(data[i][y])}" for i in main))
                  for y in OUT}
    e09,checks = static_bridge(data,eligible)
    low = [r["min"]["removed"] for r in reports]
    summary = dict(
        exploratory=True, last_month_deletions=reports, signs=directions,
        spot_gap_disagreements=len(flips),
        gap_matches_when_spot_differs=sum(sign(data[i-1]["spread"])*sign(data[i]["Q"])>0 for i in flips),
        real_bill_ore_growth_r=corr([data[i-1]["sichuan5"] for i in main],[data[i-1]["ore"] for i in main])[0],
        price_gap_r=corr(g,[data[i-1]["delta_price"] for i in main])[0],
        static_check=e09, alternative_spreads=alt,
        selected_report_switch_months=[r["month"] for r in data if r["common"] and r["switch"]],
        lagged_gap_q_opposite_months=[r["month"] for r in data if r["common"] and r["Q"]*r["lagged_spread"]<0],
        strongest_event=[x for x in bymonth if x["removed"] in low],
        noncausal=True)
    return summary,{"source_event.csv":bymonth, "static_check.csv":checks, "spread_sensitivity.csv":alt}
