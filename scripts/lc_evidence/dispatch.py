"""Phase 2. Descriptive timing audit of the actual spodumene route, not a structural fit."""

from calendar import monthrange
from collections import Counter, defaultdict
from math import fsum, log, sqrt
from statistics import mean

from .record import HERE, VERIFY, audit, close, mapped, measurement, months, read, require, rows

PLAN = HERE / "dispatch_scope.json"
S = read(PLAN)
PHASE1 = VERIFY / "lc_evidence_phase1_20261217.json"
SUPP = VERIFY / "lc_evidence_supplement_20261217.json"
GRID = months(*S["dates"])
LAGS = tuple(S["lags"])
TOL = S["ties"]
OUT = ("Q", "U")
COMPARE = ("per_day", "total", "mica", "salt", "tonnes")
BILLS = ("sichuan5", "national5", "alternative5", "last_friday5", "sichuan4")
SIGNALS = (*BILLS, "ore", "other", "spot", "spread")
SCALE = 10_000


def sign(x):
    return (x > TOL) - (x < -TOL)


def corr(x, y):
    require(len(x) == len(y) >= 3, "Regression sample")
    xc, yc = center(x), center(y)
    xx, yy, xy = dot(xc, xc), dot(yc, yc), dot(xc, yc)
    require(min(xx, yy) > 0, "No variation")
    return xy / sqrt(xx*yy), xy / xx


def dot(x, y):
    return fsum(a*b for a,b in zip(x,y,strict=True))


def center(x):
    avg = mean(x)
    return [v-avg for v in x]


def ranks(x):
    # Exact numerical ties, using midranks.
    return [1 + sum(w < v for w in x) + (sum(w == v for w in x)-1)/2 for v in x]


def within(x, groups):
    require(len(x) == len(groups), "Group alignment")
    by = defaultdict(list)
    for xi, g in zip(x, groups):
        by[g].append(xi)
    return [xi-mean(by[g]) for xi, g in zip(x, groups)]


def project_out(x, z):
    b = corr(z, x)[1]
    return [u-b*v for u,v in zip(center(x),center(z),strict=True)]


def slope_bounds(indices, x, levels, radius):
    """Exact extrema over independently rounded monthly levels, with shared endpoints."""
    centered = center(x)
    norm = dot(centered, centered)
    require(norm > 0 and len(indices)==len(set(indices)), "Unique months and variation")
    coef = defaultdict(float)
    for i, w in zip(indices, centered, strict=True):
        require(i > 0 and levels[i-1] is not None and levels[i] is not None, "Endpoint")
        coef[i] += w / norm
        coef[i-1] -= w / norm
    lo, hi = 0., 0.
    for i, c in coef.items():
        require(0 <= radius < levels[i] <= 100-radius, "Utilization band")
        a, b = c*log(levels[i]-radius), c*log(levels[i]+radius)
        lo += min(a,b)
        hi += max(a,b)
    return lo,hi


def valid_pair(t, r):
    return (int(r["sc_t"]), int(r["sc_pct"]), int(r["total_t"])) == (
        int(t["sc_t"]), int(t["sc_pct"]), int(t["paired_t"]))


def inputs(home):
    home1 = home/"第一阶段交付_20261217"
    reg = read(PHASE1)["local_sha256"]
    table = rows(home1/"联合观察.csv", reg["联合观察.csv"])
    mask = rows(home1/"工艺与投入窗口.csv", reg["工艺与投入窗口.csv"])
    ext = home/"缺口补采_20261217/核验表"
    new = read(SUPP)["local_sha256"]
    versions = rows(ext/"工艺复核.csv", new["工艺复核.csv"])
    paired = mapped(rows(ext/"跨月同版检验.csv", new["跨月同版检验.csv"]), "month")
    f = home/"实证准备_20261216/01_投入成本/五项水平.csv"
    price = rows(f, read(audit("cost"))["local_sha256"][f.name])
    for data in (table,mask,price):
        require([r["month"] for r in data]==GRID, "Frozen calendar")
    hist = defaultdict(dict)
    for r in measurement(home, "开工率版本.csv"):
        if r["reliable_pair"]=="True":
            hist[r["month"]][r["key"]] = r
    for r in versions:
        key = r["source"]
        require(key not in hist[r["month"]], "Duplicate new report")
        hist[r["month"]][key] = r
    levels, ledger = [], []
    for i,(x,g,b) in enumerate(zip(table,mask,price,strict=True)):
        m = GRID[i]
        pi = float(x["cpi"])
        require(pi > 0, "Deflator")
        close(pi, float(b["cpi"]))
        lev = {k:float(b[k])/pi if b[k] else None for k in BILLS}
        lev["ore"], lev["spot"] = float(b["ore"])/pi, float(x["monthly_spot"])/pi
        if lev["sichuan5"] is not None:
            close(lev["sichuan5"], float(x["real_cost"]))
            lev["other"] = sum(float(b[k]) for k in ("local_acid","ash","naoh","flat")) / pi
            close(lev["sichuan5"], lev["ore"]+lev["other"])
            lev["spread"] = (lev["spot"]-lev["sichuan5"])/SCALE
        else:
            lev["other"] = lev["spread"] = None
        for k, field in (("Q","sc_t"), ("U","sc_pct"), ("total","paired_t"), ("mica","mica_t"), ("salt","salt_t")):
            lev[k] = float(x[field]) if x[field] else None
        days = monthrange(*map(int,m.split("-")))[1]
        lev["per_day"] = lev["Q"]/days if lev["Q"] else None
        lev["tonnes"] = lev["Q"]
        levels.append(lev)
        row = dict(month=m, days=days, selected=x["report"], report_date=x["report_date"],
                   previous_report=table[i-1]["report"] if i else "", evidence="",
                   switch=g["same_selected_report"]=="False" and g["route_change"]=="True",
                   t_level=lev["sichuan5"], level_total=lev["total"], output=lev["Q"], util_pct=lev["U"],
                   implied_status=x["implied_status"], quote=bool(x["contract"]))
        for k in BILLS[:4]:
            row["level_gap_"+k] = (lev["spot"]-lev[k])/SCALE if lev[k] else None
        for k, value in lev.items():
            prior = levels[i-1][k] if i else None
            row[k] = None if prior is None or value is None else (
                value-prior if k in ("tonnes","spread") else log(value/prior))
        if row["Q"] is not None:
            close(row["Q"], float(x["Q_log"]))
            close(row["U"], float(x["U_log"]))
            a = GRID[i-1]
            both = sorted(k for k in set(hist[m]) & set(hist[a])
                          if valid_pair(x,hist[m][k]) and valid_pair(table[i-1],hist[a][k]))
            require(both and m in paired, "No common report corroborates both endpoints")
            row["evidence"]="|".join(both)
        if row["sichuan5"] is not None:
            close(row["sichuan5"], float(x["dlog_cost"]))
            row["delta_price"] = (lev["spot"]-levels[i-1]["spot"])/SCALE
            row["delta_bill"] = (lev["sichuan5"]-levels[i-1]["sichuan5"])/SCALE
            row["delta_ore"] = (lev["ore"]-levels[i-1]["ore"])/SCALE
            row["delta_other"] = row["delta_bill"]-row["delta_ore"]
            close(row["spread"], row["delta_price"]-row["delta_bill"])
        else:
            row.update(delta_price=None, delta_bill=None, delta_ore=None, delta_other=None)
        ledger.append(row)
    require(sum(bool(r["evidence"]) for r in ledger)==32, "Paired changes")
    return ledger,mask


def eligible(data, i, lags):
    return (data[i]["Q"] is not None and data[i]["U"] is not None and
            all(0 <= i-k < len(data) and data[i-k]["sichuan5"] is not None for k in lags))


def overlap_drop(indices, lags, removed):
    return [i for i in indices if removed not in {i, i-1}
            and all(removed not in (i-k,i-k-1) for k in lags)]


def summarize(data, indices, lag, y, signal="sichuan5", adjust=""):
    x = [data[i-lag][signal] for i in indices]
    z = [data[i][y] for i in indices]
    if adjust in ("year", "season"):
        ids = [GRID[i][:4] if adjust=="year" else GRID[i][5:] for i in indices]
        x, z = within(x,ids), within(z,ids)
    elif adjust=="partial_spot":
        p = [data[i-lag]["spot"] for i in indices]
        x, z = project_out(x,p), project_out(z,p)
    else:
        require(not adjust, "Unknown adjustment")
    r,b = corr(x,z)
    same = sum(sign(a)*sign(v)>0 for a,v in zip(x,z))
    against = sum(sign(a)*sign(v)<0 for a,v in zip(x,z))
    return dict(n=len(z), lag=lag, outcome=y, signal=signal, r=r, slope=b, rho=corr(ranks(x),ranks(z))[0],
                same=same, opposite=against, zero=len(x)-same-against)


def strict_winner(stats, metric="r"):
    order = sorted(stats,key=lambda s:s[metric])
    if order[0][metric] >= -TOL or order[1][metric]-order[0][metric] <= TOL:
        return None
    return order[0]["lag"]


def runs(idx):
    segs=[]
    for i in idx:
        if not segs or segs[-1][-1] != i-1:
            segs.append([])
        segs[-1].append(i)
    return segs


def main_windows(data, mask):
    all_i = list(range(len(data)))
    main = [i for i in all_i if eligible(data,i,LAGS)]
    require(len(main)==S["common_n"], "Primary sample")
    windows=[]
    for k in LAGS:
        nested=[i for i in all_i if eligible(data,i,range(k+1))]
        exact=[i for i in all_i if eligible(data,i,[k])]
        require(nested==[i for i in all_i if mask[i][f"through_{k}"]=="True"]
                and len(nested)==S["nested_n"][k], "Mask mismatch")
        for spec, ii in [("common",main),("through",nested),("available",exact)]:
            for y in OUT:
                windows.append(dict(window=spec, **summarize(data,ii,k,y)))
        for i,row in enumerate(data):
            row[f"through_{k}"]=i in nested
            row[f"available_{k}"]=i in exact
            row[f"input_lag{k}"]=data[i-k]["sichuan5"] if i>=k else None
    return main,windows


def sensitivity(data, main):
    # One common calendar for comparing all four lags in every re-fit.
    groups = runs(main)
    years = sorted({GRID[i][:4] for i in main})
    specs = [("base", main),("same_report",[i for i in main if not data[i]["switch"]]),
             ("omit_202310",[i for i in main if GRID[i]!="2023-10"]),
             ("year",main),("season",main),("partial_spot", main),
             ("jul_sep",[i for i in main if GRID[i][5:] in ("07","08","09")])]
    specs += [("exclude_"+yr,[i for i in main if GRID[i][:4]!=yr]) for yr in years]
    specs += [("only_"+yr,[i for i in main if GRID[i][:4]==yr]) for yr in years]
    specs += [(f"omit_run_{j+1}",[i for i in main if i not in segment]) for j,segment in enumerate(groups)]
    compare = []
    drops = []
    votes = []
    def fit(spec, ids, y, k, signal):
        method = spec if spec in ("year","season","partial_spot") else ""
        return dict(spec=spec, **summarize(data,ids,k,y,signal,method))
    def vote(spec, y, key, results):
        votes.append(dict(spec=spec,outcome=y,metric=key,lag=strict_winner(results,key)))
    for spec, ids in specs:
        for signal in SIGNALS if spec=="base" else ("sichuan5","spread","delta_price"):
            if spec=="partial_spot" and signal!="sichuan5":
                continue
            outcomes = (*OUT,*COMPARE) if spec=="base" else OUT
            for y in outcomes:
                ss = [fit(spec,ids,y,k,signal) for k in LAGS]
                compare.extend(ss)
                if spec=="base" and y in (*OUT,"per_day") and signal in BILLS[:4]:
                    for metric in ("r","rho"):
                        vote(signal,y,metric,ss)
                if spec.startswith(("exclude_","omit_run_")) and y in OUT and signal=="sichuan5":
                    vote(spec,y,"r",ss)

    for family, omissions in (("outcome",main), ("source",range(len(data)))):
        for omitted in omissions:
            ids = ([i for i in main if i != omitted] if family=="outcome"
                   else overlap_drop(main,LAGS,omitted))
            if ids==main:
                continue
            for y in OUT:
                for signal in ("sichuan5","spread"):
                    ss = [summarize(data,ids,k,y,signal) for k in LAGS]
                    for s in ss:
                        drops.append(dict(family=family,removed=GRID[omitted],
                                          excluded=len(main)-len(ids),**s))
                    if family=="outcome" and signal=="sichuan5":
                        vote(GRID[omitted],y,"r",ss)

    for future in (1,2):
        ids=[i for i in main if eligible(data,i,range(-future,4))]
        for j in range(-future,4):
            for y in OUT:
                compare.append(fit(f"placebo_{future}",ids,y,j,"sichuan5"))
    bounds = []
    for signal in ("sichuan5","spread"):
        for k in LAGS:
            x=[data[i-k][signal] for i in main]
            lo,hi=slope_bounds(main,x,[v["util_pct"] for v in data],S["rounding_pp"])
            b=corr(x,[data[i]["U"] for i in main])[1]
            require(lo <= b <= hi, "Slope outside shared endpoints")
            bounds.append(dict(signal=signal,lag=k,low=lo,slope=b,high=hi))
    winners = {s["lag"] for s in votes}
    candidate = next(iter(winners)) if len(winners)==1 else None
    stability=[]
    for family in ("source","outcome"):
        for y in OUT:
            for signal in ("sichuan5","spread"):
                for k in LAGS:
                    subset = [r for r in drops if (r["family"],r["outcome"],r["signal"],r["lag"]) ==
                              (family,y,signal,k)]
                    low, high = (f(subset,key=lambda r:r["r"]) for f in (min,max))
                    stability.append(dict(family=family,outcome=y,signal=signal,lag=k,
                                          n_fits=len(subset), min_r=low["r"], min_removed=low["removed"],
                                          max_r=high["r"], max_removed=high["removed"],
                                          min_n=min(r["n"] for r in subset)))
    influence = []
    for y in OUT:
        winners_one = Counter(str(r["lag"]) for r in votes if r["spec"] in GRID and r["outcome"]==y)
        influence.append(dict(outcome=y,months=len(main),minimum_r_counts=dict(winners_one)))
    return dict(candidate=candidate, rounding=bounds, stability=stability, leave_one=influence,
                vote_count=len(votes), runs=[[GRID[seg[0]],GRID[seg[-1]],len(seg)] for seg in groups]), {
        "contrasts.csv":compare, "deletions.csv":drops, "rank_checks.csv":votes, "rounding.csv":bounds,
        "stability.csv":stability,
    }


def benchmark(data, main):
    """Follow-up diagnostics: compare changes in the price less the bill with simple baselines."""
    def show(name,ids,y):
        signal = lambda key:[data[i-1][key] for i in ids]
        target = [data[i][y] for i in ids]
        move, p, ore, rest = (signal(k) for k in ("spread","delta_price","delta_ore","delta_other"))
        c = signal("delta_bill")
        n = len(ids)
        comp = [dot(center(x),center(target))/(n-1) for x in (move,p,ore,rest)]
        close(comp[0], comp[1]-comp[2]-comp[3])
        base = [sign(t) for t in target]
        def hits(a):
            return sum(sign(x)==k and k!=0 for x,k in zip(a,base))
        return dict(group=name,n=n,outcome=y,spread_r=corr(move,target)[0], spot_r=corr(p,target)[0],
                    spread_vs_price=corr(move,p)[0], bill_vs_ore=corr(c,ore)[0],
                    spread_hits=hits(move), price_hits=hits(p), up=sum(k>0 for k in base),
                    down=sum(k<0 for k in base), flat=sum(k==0 for k in base),
                    price_spread_disagree=sum(sign(x)!=sign(z) for x,z in zip(p,move)),
                    cov_spread=comp[0],cov_price=comp[1],cov_neg_ore=-comp[2],cov_neg_other=-comp[3])
    stats = []
    for name, ids in [
            ("common",main),
            ("through_1",[i for i in range(len(data)) if eligible(data,i,[0,1])]),
            ("available_1",[i for i in range(len(data)) if eligible(data,i,[1])])]:
        for y in (*OUT, *COMPARE, "relative_total","relative_others"):
            stats.append(show(name,ids,y))
    return stats


def annotate(data, main):
    for i,x in enumerate(data):
        in_main = i in main
        valid = x["Q"] is not None
        x["common"]=in_main
        x["relative_total"]=x["Q"]-x["total"] if valid else None
        x["relative_others"]=None
        if valid:
            after = x["level_total"]-x["output"]
            before = data[i-1]["level_total"]-data[i-1]["output"]
            x["relative_others"]=x["Q"]-log(after/before)
        x["lagged_spread"]=data[i-1]["spread"] if i else None
        x["lagged_price_change"]=data[i-1]["delta_price"] if i else None
        missing=sorted({GRID[j] for k in LAGS for j in (i-k,i-k-1)
                        if 0<=j<len(data) and data[j]["t_level"] is None})
        x["missing_levels"]="|".join(missing)
        why=[]
        if not valid:
            why.append("无相邻工艺样本")
        if i < 4:
            why.append("窗口前端不足")
        if missing:
            why.append("投入端点缺失")
        require(bool(why)!=in_main, "Unexplained sample selection")
        x["exclusion"]="；".join(why)
        flags=[]
        if valid:
            if sign(x["Q"])!=sign(x["U"]):
                flags.append("产量与开工不同向")
            if sign(x["Q"])*sign(x["total"])<0:
                flags.append("全国与工艺反向")
            if sign(x["Q"])!=sign(x["per_day"]):
                flags.append("日均量与月总量方向不同")
            if x["switch"]:
                flags.append("所选报告切换，已同版复核")
            if x["lagged_spread"] is not None:
                if sign(x["Q"])*sign(x["lagged_spread"])<0:
                    flags.append("上月价差与本月产量反向")
                if sign(x["lagged_price_change"])!=sign(x["lagged_spread"]):
                    flags.append("上月现货与价差方向不同")
            if x["delta_bill"] is not None and sign(x["delta_bill"])==sign(x["delta_price"]):
                flags.append("当期现货与投入同向")
        x["checks"]="；".join(flags)
        x["identified"]=False


def build(home):
    data, masks=inputs(home)
    main, windows=main_windows(data,masks)
    annotate(data,main)
    report, tables=sensitivity(data,main)
    compare=tables["contrasts.csv"]
    bench=benchmark(data,main)
    public=[r for r in compare if (
        (r["outcome"] in OUT and (r["signal"]=="sichuan5" or
         (r["signal"]=="spread" and (r["lag"]==1 or r["spec"]=="base"))))
        or (r["spec"]=="base" and r["signal"]=="sichuan5" and
            r["outcome"] in ("per_day","tonnes")))]
    # Publish no price, tonnage, or utilization levels and no monthly records.
    report.update(windows=windows, contrasts=public, benchmark=bench,
                  common_selected=sum(not data[i]["switch"] for i in main),
                  common_report=sum(bool(data[i]["evidence"]) for i in main),
                  common_quotes=sum(data[i]["quote"] for i in main),
                  report_pairs=sum(bool(x["evidence"]) for x in data),
                  eligible_months=[GRID[i] for i in main], causal_identification=False,
                  forecast=False, real_data_estimation=False)
    tables.update({"calendar.csv":data, "windows.csv":windows, "benchmarks.csv":bench})
    return report,tables
