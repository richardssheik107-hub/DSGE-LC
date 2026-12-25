"""Downstream working-stock Euler restrictions under explicit measurement scenarios."""

import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

from . import live_rent_data as src
from .record import close, digest, fingerprints, finish, private_directory, read, require

P = src.PLAN
OUT = src.OUT
EXTRA = src.REG.with_name("lc_evidence_live_rent_overlap_20261225.json")
FILES = [*src.FILES,EXTRA,Path(__file__).resolve()]


def discount(obs, convention, term, beta):
    n = obs[term+"_n"]
    require(n>0,"Maturity")
    if convention=="beta":
        return beta
    if convention=="annual_3M":
        return (1+obs["annual3"])**(-n/365)
    rates = {"3M":obs["annual3"],"1Y":obs["annual12"],"earlier_3M":obs["prior3"],"flat":0.}
    return 1/(1+rates[convention]*n/365)


def boundary(s, x, a, h, b, eta, service_factor):
    """Stocks and increments in fixed Qbar, P in Pbar, h=F/P. An inequality, not a forecast."""
    require(min(s,s-x,a,h,b,service_factor)>0 and eta>=0, "Positive interior quantities, prices and SDF")
    rent0 = 1-b*h
    floor = service_factor*max(0.,-x)/s
    target = rent0-floor
    implied = s*rent0/service_factor if not eta else None
    if eta:
        cap0 = (x+a*rent0/eta)/b
        cap = (x+a*target/eta)/b
        possible = cap > -s
        draw = max(0.,-cap/s)
        # A one-unit change in the risk-adjusted next increment changes the
        # service rate by -b*eta/a. A larger stock change can only tighten it.
        close(rent0+eta*(x-b*cap)/a,floor,1.e-12)
        close(rent0+eta*(x-b*cap0)/a,0.,1.e-12)
    else:
        cap0=cap=draw=None
        possible = target>0
        require((implied>max(0.,-x))==possible,"Receipt and use equivalence")
    return dict(current=x,stock=s,future_lower=-s,ratio=h,real_spot=a,b=b,eta=eta,factor=service_factor,
                rent0=rent0,service_floor=floor,implied_use=implied,cap0=cap0,cap=cap,
                draw_fraction=draw,possible=int(possible))


def design():
    options = [("reference",P["rank"],P["reference"])]
    for k,z in P["single_changes"].items():
        options.append((k,P["rank"],dict(P["reference"],**z)))
    for rank,mark,key in product(P["ranks"],("close1","settle1"),("spot","wind")):
        cfg = dict(P["reference"],quote=mark,spot=key)
        options.append((f"combo{rank}_{mark}_{key}",rank,cfg))
    return options


def build(tape,parameters):
    """Keep all 17 levels for price-only checks and all 16 differences for the Euler test."""
    zero, records = [], []
    for case,rank,cfg in design():
        lines = [r for r in tape if r["rank"]==rank]
        require(len(lines)==len(src.HISTORY),"Fixed levels")
        k = parameters["kappa"][cfg["scale"]]/parameters["alpha"]
        for j,r in enumerate(lines):
            b = discount(r,cfg["rate"],cfg["term"],parameters["beta"])
            h = r[cfg["quote"]]/r[cfg["spot"]]
            a = r[cfg["spot"]]/r[cfg["cpi"]+"_cpi"]/r["pbar"]
            fee = (h-1)*365/r[cfg["term"]+"_n"]
            quality = int(cfg["quote"]=="settle1" and r["flag"])
            zero.append(dict(case=case,month=r["month"],flagged=quality,discount=b,ratio=h,
                             zero_service=1-b*h,required_simple_rate=fee))
            if not j:
                continue
            prev = lines[j-1]
            for clock in P["clocks"]:
                s = r[clock+"_stock"]*cfg["stock_share"]/r["qbar"]
                x = s-prev[clock+"_stock"]*cfg["stock_share"]/r["qbar"]
                require(r[clock]>prev[clock],"Non-overlapping endpoints")
                for eta in parameters["eta"]:
                    info = boundary(s,x,a,h,b,eta,k)
                    require(all(v is None or isfinite(v) for v in info.values()),"Finite bounds")
                    records.append(dict(case=case,month=r["month"],clock=clock,flagged=quality,**info))
    return zero,records


def central(xs):
    xs = list(xs)
    return median(xs) if xs else None


def overlap(rows):
    """Additional check after the first summary. Keep every original horizon and parameter."""
    result, sets = {}, {}
    for c in P["clocks"]:
        v = [r for r in rows if r["clock"]==c]
        sets[c] = {}
        for eta in (0,1,4):
            sets[c][eta] = {t["month"] for t in v if t["eta"]==eta and
                            (not t["possible"] if not eta else t["cap"]<=0)}
        base = [r for r in v if r["eta"]==0]
        strict = [r for r in base if r["current"]+r["b"]*r["stock"]>0]
        limit = None
        if len(strict)==len(base):
            limit = max(r["real_spot"]*(r["service_floor"]-r["rent0"])/
                        (r["current"]+r["b"]*r["stock"]) for r in base)
            for eta in (1,4):
                require((eta>limit)==all(r["possible"] for r in v if r["eta"]==eta),
                        "Physical lower bound on curvature")
        result[c] = dict(zero_and_one=len(sets[c][0]&sets[c][1]),
                         zero_and_four=len(sets[c][0]&sets[c][4]),
                         one_and_four=len(sets[c][1]&sets[c][4]),
                         every_eta_count=sum(r["current"]<=0 and not r["possible"] for r in base),
                         positive_denominators=len(strict),eta_strictly_above=limit)
    result["same_month"] = {str(k):len(sets["before"][k]&sets["end"][k]) for k in (0,1,4)}
    return result


def summary(zero,rows):
    needed = [v["required_simple_rate"]*100 for v in zero]
    summary0 = dict(n=len(zero),flagged=sum(r["flagged"] for r in zero),
                    nonpositive=sum(v["zero_service"]<=0 for v in zero),
                    median_zero_pct=100*central(v["zero_service"] for v in zero),
                    range_zero_pct=[100*f(v["zero_service"] for v in zero) for f in (min,max)],
                    break_even_annual_pct=[min(needed),median(needed),max(needed)])
    out = {}
    for clock in P["clocks"]:
        data = [v for v in rows if v["clock"]==clock]
        base = [v for v in data if v["eta"]==0]
        implied = [r["implied_use"] for r in base if r["possible"]]
        item = dict(n=len(base),nonpositive=sum(v["rent0"]<=0 for v in base),
                    no_room=sum(1-v["possible"] for v in base),
                    possible_use_mid=central(implied),use_over_one=sum(t>1 for t in implied))
        for eta in (1,4):
            group = [v for v in data if v["eta"]==eta]
            require(len(group)==len(base),"Common count")
            draw = [v for v in group if v["cap"]<=0]
            item[str(eta)] = dict(no_room=sum(1-v["possible"] for v in group),
                                  zero_floor_no_room=sum(v["cap0"]<=v["future_lower"] for v in group),
                                  zero_floor_draw=sum(v["cap0"]<=0 for v in group),
                                  draw=len(draw),draw_possible=sum(t["possible"] for t in draw),
                                  cap_in_qbar=[f(r["cap"] for r in group) for f in (min,median,max)],
                                  draw_mid=central(r["draw_fraction"] for r in draw),
                                  draw_worst=max((r["draw_fraction"] for r in draw),default=0.))
        out[clock]=item
    return dict(price=summary0,**out,overlap=overlap(rows))


def compare(zero,records):
    all_cases,grid,valid = {},[],[]
    for name,_,_ in design():
        panel = [r for r in zero if r["case"]==name]
        d = [r for r in records if r["case"]==name]
        cur = summary(panel,d)
        if name.startswith("combo"):
            grid.append(cur)
            valid.append(summary([r for r in panel if not r["flagged"]],
                                 [r for r in d if not r["flagged"]]))
        else:
            all_cases[name] = cur
    def span(xs):
        def bounds(ys):
            ys=list(ys)
            return [min(ys),max(ys)]
        agg = {"combinations":len(xs),"price_n":bounds(t["price"]["n"] for t in xs),
               "nonpositive":bounds(t["price"]["nonpositive"] for t in xs)}
        for c in P["clocks"]:
            z = {key:bounds(t[c][key] for t in xs) for key in ("n","nonpositive","no_room")}
            for k in ("1","4"):
                z[k] = {key:bounds(t[c][k][key] for t in xs) for key in
                        ("no_room","draw","zero_floor_draw","zero_floor_no_room")}
            agg[c]=z
        return agg
    return all_cases,span(grid),span(valid)


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return round(x,8) if isinstance(x,float) else x


def run(base,out):
    require(read(EXTRA)["parent_lf"]==digest(src.REG,True),"Original design changed")
    out = private_directory(out)
    tape = src.load(base)
    parameters = src.constants()
    prices,records = build(tape,parameters)
    comparisons,grid,clean = compare(prices,records)
    main = [z for z in tape if z["rank"]==P["rank"]]
    clock = {key:[f(v[key] for v in main) for f in (min,max)] for key in
             ("before_days","end_days","tenth_n","terminal_n")}
    clock["different_terminal"] = sum(z["tenth"]!=z["terminal"] for z in main)
    result = dict(sha256_lf=fingerprints(FILES),calibration=parameters,clock=clock,
                  cases=comparisons,grid=grid,unflagged=clean,
                  prices=len(prices),thresholds=len(records),levels=len(tape))
    return finish(out,rounded(result),rounded({"levels.csv":tape,"discount.csv":prices,"bounds.csv":records}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cert = run(args.base,args.out)
    print(cert["clock"],cert["cases"]["reference"])
