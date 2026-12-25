"""Section 364. Scale diagnostics for downstream lithium carbonate stocks. Offline only."""

import argparse
from calendar import monthrange
from datetime import date
from math import ceil, floor
from pathlib import Path
from statistics import fmean, median

from .record import (ROOT, VERIFY, audit, check_hashes, close, digest, doc, fingerprints, finish,
                     intake, mapped, months, private_directory, read, require, rows)

REF = ROOT/"references"
REG = REF/"lc_evidence_live_cover_20261225.json"
OUT = VERIFY/REG.name
PLAN = read(REG)
PRE, CHECK, CONTEXT = [months(*PLAN[k]) for k in ("pre", "check", "context")]
MONTHS = PRE+CHECK
BOOK = REF/"trade_inventory_bridge_20261210.json"
INTAKE = REF/doc("intake").name
METHOD = REF/"lc_evidence_plant_coverage_20261220.json"
TECH = REF/"lc_evidence_route_20261216.json"
ROUTES, DEMAND, CHART = [VERIFY/("lc_evidence_"+k+"_20261225.json") for k in
                         ("emp_routes","emp_steel_demand","late_overlap")]
FILES = [REG,BOOK,INTAKE,doc("intake"),METHOD,TECH,audit("usage"),audit("technology"),
         ROUTES,DEMAND,CHART,Path(__file__)]
FLOWS = ("primary","total","availability","balance","survey","issuer_low","issuer_high")
SCALES = ("primary","total","days")


def scale(name):
    """Fixed pre-window scenario in months. No inference about usable or owned quantities."""
    require(name in SCALES, "Choose primary, total or days")
    record = read(OUT)
    check_hashes(record, FILES)
    return record["scales"][name]


def ndays(m):
    return monthrange(*map(int,m.split("-")))[1]


def month_groups(data):
    """Retain dates within each block; never join by worksheet row position."""
    by_date = mapped(data, "date")
    require(sorted(by_date)==list(by_date), "Input weekly dates not sorted")
    grouped = {}
    for d,r in by_date.items():
        require(date.fromisoformat(d).isoformat()==d, "Date format")
        grouped.setdefault(d[:7],[]).append(r)
    return grouped


def compatible(stock, days, pad=0.05):
    """As in 48b, a common scale need only exist, not equal measured daily usage."""
    require(stock["date"]==days["date"],"Match dates exactly")
    intervals = []
    for k,j in (("downstream_t","down_days"),("smelter_t","up_days"),("other_t","other_days")):
        s,d = float(stock[k]),float(days[j])
        require(s>0.5 and d>pad>0, "Positive display intervals")
        intervals.append(((s-.5)/(d+pad),(s+.5)/(d-pad)))
    return max(z[0] for z in intervals)<=min(z[1] for z in intervals)


def verify_methods(base, home):
    require(digest(INTAKE,True)==read(doc("intake"))["source_sha256"], "Phase-1 registry")
    refs = [v for v in read(INTAKE)["local_inputs"] if v["path"].endswith("月度贸易对照.csv")]
    require(len(refs)==1, "Trade table")
    r = refs[0]
    trade = mapped(rows(home/r["path"],r["sha256"]), "month")
    desc = read(METHOD)["method"]["smm103426017"]
    archived = base/"排产时点_20261220/库存口径/原件"/desc["file"]
    require(digest(archived)==desc["sha256"] and all(t in archived.read_text(encoding="utf8")
                                                    for t in desc["anchors"]), "SMM days methodology")
    notes = read(TECH)
    article = notes["documents"]["SMM_MET"]
    require(digest(home/"实证准备_20261216/30_耗用与采购原件"/article["file"])==article["sha256"],
            "SMM cathode coefficients")
    a = read(audit("technology"))
    keys = a["coefficient_order"]
    rates = a["coefficients"]
    require(keys==["LFP","LCO","LMO","ordinary"] and
            rates["survey"]==[notes["SMM_MET_direct"][k] for k in keys], "Coefficient order")
    ranges = read(audit("usage"))["direct_LC_ranges"]
    for i,k in enumerate(("issuer_low","issuer_high")):
        require(rates[k]==[ranges[z][i] for z in keys], "Issuer coefficients")
    return trade,rates


def coverage_layers(weeks, daybook):
    out = []
    for t in MONTHS:
        lookup = {r["date"]:r for r in weeks[t]}
        for r in daybook.get(t,[]):
            w = lookup.get(r["date"])
            out.append(dict(month=t,date=r["date"],end=int(r==daybook[t][-1]),same=int(w is not None),
                            down_days=r["down_days"],conversion=float(r["down_days"])/ndays(t),
                            common=None if not w else int(compatible(w,r)),
                            wide=None if not w else int(compatible(w,r,.5))))
    return out


def edition_ranges(copies):
    eligible = [r for r in copies if r["status"] in ("selected","other_pair")]
    require(sum(r["status"]=="selected" for r in eligible)==1, "Selected production edition")
    flows = [(sum(float(r[k+"_t"]) for k in ("sc","mica","salt")),float(r["total_t"])) for r in eligible]
    return {k:(min(col),max(col)) for k,col in zip(("primary","total"),zip(*flows))}


def monthly(base):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    route = base/"真实校准_20261225/工艺A"
    trade, rates = verify_methods(base,home)
    weeks = month_groups(intake(home,"lc_inventory.csv"))
    daybook = month_groups(intake(home,"inventory_days.csv"))
    require(list(weeks)==MONTHS and list(daybook)==MONTHS[2:], "Workbook coverage")
    context = mapped(intake(home,"monthly_context.csv"),"month")
    materials = {r["date"][:7]:r for r in intake(home,"cathodes.csv")}
    def certified(k):
        return rows(route/k,read(ROUTES)["local_sha256"][k])
    selected = mapped(certified("routes.csv"),"month")
    editions = certified("editions.csv")
    levels, previous = [], None
    for t in MONTHS:
        w = weeks[t]
        end = w[-1]
        c,y,r = context[t],materials[t],selected[t]
        require(end["date"]==c["inventory_on"] and len(w)>=2, "Final week")
        close(float(end["stock_t"]),float(c["stock_t"]))
        close(float(end["smelter_t"]),float(c["smelter_t"]))
        layers = [float(end[k+"_t"]) for k in ("downstream","smelter","other")]
        down = layers[0]
        total_stock = float(end["stock_t"])
        close(total_stock-sum(layers),float(end["total_minus_three"]))
        for src,k in (("supplement_M_t","M_t"),("supplement_X_t","X_t")):
            close(float(trade[t][src]),float(c[k]))
        require(c["trade_source"]==trade[t]["supplement_source"] and
                (t not in PRE or c["trade_source"]=="book_20251016"), "Trade source")
        net = float(c["M_t"])-float(c["X_t"])
        close(net,float(c["net_calc_t"]),1e-6)
        primary = sum(float(r[k+"_t"]) for k in ("sc","mica","salt"))
        total = float(r["total_t"])
        close(primary,float(r["primary_t"]))
        close(primary+float(r["recycle_t"]),total+float(r["sum_gap_t"]))
        output = float(y["lc_output_t"])
        close(output,float(c["lc_output_t"]))
        if t in PRE:
            close(output,total)
        available = output+net
        # An illustrative no-loss closure. It contains downstream stocks on both sides.
        flows = dict(primary=primary,total=total,availability=available,
                     balance=available+previous-total_stock if previous is not None else None)
        previous = total_stock
        basket = [float(y[k+"_t"]) for k in ("lfp","lco","lmo")]
        basket.append(float(y["ncm333_t"])+float(y["ncm523_t"]))
        for label,coef in rates.items():
            flows[label] = sum(a*b for a,b in zip(basket,coef,strict=True))
        require(all(v is None or v>0 for v in flows.values()) and down>0, "Non-positive proxy")
        values = dict(month=t,stage="pre" if t in PRE else "check",label=end["date"],weeks=len(w),
                      lag=ndays(t)-int(end["date"][-2:]),row=end["source_row"],
                      downstream_t=down,smelter_t=layers[1],other_t=layers[2],chain_t=total_stock,
                      discrepancy_t=end["total_minus_three"],report=r["report"],report_date=r["report_date"],
                      source=r["source_url"],report_hash=r["sha256"],worksheet_t=output,net_t=net,
                      trade_source=c["trade_source"],material_row=y["source_row"])
        for k in FLOWS:
            values[k+"_t"] = flows[k]
            values[k] = down/flows[k] if flows[k] else None
        versions = edition_ranges([v for v in editions if v["month"]==t])
        for k,bounds in versions.items():
            values[k+"_penultimate"] = float(w[-2]["downstream_t"])/flows[k]
            values[k+"_weekly_mean"] = fmean(float(z["downstream_t"]) for z in w)/flows[k]
            values[k+"_edition_min"] = down/bounds[1]
            values[k+"_edition_max"] = down/bounds[0]
            require(values[k+"_edition_min"]<=values[k]<=values[k+"_edition_max"],"Version envelope")
        tag = daybook[t][-1] if t in daybook else None
        if tag:
            require(c["inventory_days_on"]==tag["date"],"Day date")
            close(float(c["down_days"]),float(tag["down_days"]))
        values.update(days_label=tag["date"] if tag else "",days=float(tag["down_days"])/ndays(t) if tag else None,
                      days30=float(tag["down_days"])/30 if tag else None)
        levels.append(values)
    return levels,coverage_layers(weeks,daybook)


def later(base):
    root = base/"真实校准_20261225/钢联需求B"
    use, stocks = [rows(root/n,read(DEMAND)["local_sha256"][n]) for n in ("use.csv","stocks.csv")]
    graphs = rows(base/"改期与市场_20261225/后期核验A/weekly_interval.csv",
                  read(CHART)["local_sha256"]["weekly_interval.csv"])
    keep = [r for r in use if r["strict"]=="True"]
    require([r["period"] for r in keep]==CONTEXT and not {r["period"][:7] for r in stocks}.intersection(
            r["period"] for r in use), "No overlapping same-survey month")
    res = []
    for v in keep:
        t = v["period"]
        q = float(v["use_t"])
        end = max([r for r in graphs if r["date"][:7]==t],key=lambda r:r["date"])
        require(v["grade"]=="body" and v["posted"][:10]==v["path_day"] and int(v["days_after_end"])>0
                and q>0,"Strict usage")
        bounds = {k:float(end["downstream_"+k])/q for k in ("lo","hi")}
        require(0<bounds["lo"]<=bounds["hi"], "Chart bounds")
        res.append(dict(month=t,label=end["date"],use_t=q,posted=v["posted"],url=v["source"],
                        article_sha=v["sha256"],**bounds))
    return res


def summarize(values):
    require(len(values)>1 and min(values)>0,"Need multiple positive values")
    omission = [median(values[:i]+values[i+1:]) for i in range(len(values))]
    return dict(n=len(values),median=median(values),mean=fmean(values),span=[min(values),max(values)],
                omit=[min(omission),max(omission)])


def stats(data,checks):
    result = {}
    for k in (*FLOWS,"days"):
        eligible = [x for x in data if x[k] is not None]
        metrics = summarize([x[k] for x in eligible])
        if k in FLOWS:
            den = [x[k+"_t"] for x in eligible]
            metrics["flow_max_over_min"] = max(den)/min(den)
            metrics["flow_over_primary"] = median(x[k+"_t"]/x["primary_t"] for x in eligible)
        if k in ("primary","total"):
            for col in ("penultimate","weekly_mean","edition_min","edition_max"):
                metrics[col] = median(x[k+"_"+col] for x in eligible)
        result[k] = metrics
    actual = [r for r in checks if r["same"]]
    eom = [r for r in checks if r["end"]]
    return dict(covers=result,weeks=sum(x["weeks"] for x in data),max_gap=max(x["lag"] for x in data),
                end_gap=sum(float(x["discrepancy_t"])!=0 for x in data),
                day_checks=dict(labels=len(checks),common_labels=len(actual),common=sum(r["common"] for r in actual),
                                loose=sum(r["wide"] for r in actual),final=len(eom),same=sum(r["same"] for r in eom),
                                final_joint=sum(r["common"] or 0 for r in eom),
                                fixed30=median(x["days30"] for x in data if x["days30"] is not None)))


def public(obj):
    if isinstance(obj,dict):
        return {k:public(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [public(v) for v in obj]
    return round(obj,4) if isinstance(obj,float) else obj


def run(base,book,out):
    out = private_directory(out)
    require(digest(book)==read(BOOK)["source_workbook_sha256"],"Workbook edition")
    levels,days = monthly(base)
    later_rows = later(base)
    summary = {key:stats([x for x in levels if x["stage"]==key],[z for z in days if z["month"] in span])
               for key,span in (("pre",PRE),("check",CHECK))}
    selected = summary["pre"]["covers"]
    anchors = [dict(scale=k,months=selected[k]["median"],n=selected[k]["n"]) for k in SCALES]
    scales = {x["scale"]:round(x["months"],PLAN["precision"]) for x in anchors}
    lower = floor(100*median(v["lo"] for v in later_rows))/100
    upper = ceil(100*median(v["hi"] for v in later_rows))/100
    report = dict(sha256_lf=fingerprints(FILES),scales=scales,**public(summary),
                  separate_chart=dict(months=len(later_rows),median_outer=[lower,upper]))
    return finish(out,report,{"coverage.csv":levels,"days.csv":days,"chart.csv":later_rows,"anchors.csv":anchors})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(**vars(args))["scales"])
