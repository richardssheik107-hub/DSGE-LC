"""Project clocks, E10-E12 service profiles and conditional production bounds."""

from dataclasses import replace
from datetime import date
from itertools import product
from math import fsum
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog

from model.dsge.parameters import Parameters
from model.dsge.state import State, effective_capacity, next_state

from .record import HERE, ROOT, VERIFY, audit, close, digest, mapped, months, read, require, rows

PLAN = HERE/"buildout_scope.json"
CFG = read(PLAN)
PREV = VERIFY/"lc_evidence_dispatch_20261217.json"
FIRST = VERIFY/"lc_evidence_phase1_20261217.json"
SUP = VERIFY/"lc_evidence_supplement_20261217.json"
EXIT = read(HERE/"capacity_scope.json")["depreciation"]
TOL = CFG["tolerance"]
FILES = [PLAN, PREV, FIRST, SUP, HERE/"capacity_scope.json", audit("anju"), audit("project_case"),
         ROOT/"model/dsge/parameters.py", ROOT/"model/dsge/state.py", ROOT/"docs/06_equation_chain.md"]


def gap(start, end):
    return len(months(start, end))-1


def inputs(home):
    import pypdfium2 as pdf
    ex = home/"实证准备_20261216"
    def certified(k, folder, name):
        return rows(ex/folder/name, read(audit(k))["local_sha256"][name])
    dates = certified("anju", "20_安居项目对照", "项目节点.csv")
    yx = certified("project_case", "04_建设时点核验", "分线与项目时点.csv")
    timing = certified("project_case", "04_建设时点核验", "两线爬坡条件.csv")
    require({"2024H1","2024Q3","2023-10-26","2023-12-21"} <= {v["period"] for v in dates}, "Anju")
    require({"2021-03-24","2022-06-30","2022-08-09","2022-10-15"} <=
            {v["event_or_report_date"] for v in yx}, "Yongxing")
    folder = home/"缺口补采_20261217"
    def source(name):
        key = "企业与气价/" + name
        return rows(folder/key, read(SUP)["tables_read_or_catalogued"][key])
    catalog = mapped(source("01_来源与排除清单.csv"), "编号")
    pages = [("TQ2025",103,["表5-33", "以上数据包含委外加工", "35,29436,67852,405"]),
             ("TQ0409",4,["2023年10月26日", "12月21日", "该项目处于产能爬坡阶段"]),
             ("TQ0411",5,["安居工厂正处于产能爬坡阶段"]),
             ("TQ0327",9,["2024年中完成产能爬坡", "2.3万吨/年", "1.45万吨/年", "2万吨/年电池级"])]
    evidence = []
    for label, page, terms in pages:
        src = catalog[label]
        path = folder/"企业与气价"/src["本地文件"]
        require(digest(path)==src["SHA256"], "Company PDF")
        with pdf.PdfDocument(path) as f:
            content = "".join(f[page-1].get_textpage().get_text_range().split())
        require(all(t in content for t in terms), f"Company page: {label}")
        evidence.append(dict(key=label, page=page, url=src["URL"], sha256=src["SHA256"]))
    dates2 = source("06_投产与采购事件.csv")
    require({v["期间"] for v in dates2 if v["企业"]=="天齐安居" and v["事项"]=="爬坡"} ==
            {"2024-04-09","2024-04-10"}, "April records")
    t = {int(v["年"]): (int(v["产能吨"]), int(v["产量吨"]))
         for v in source("04_天齐集团碳酸锂.csv") if v["用途"]=="样本内年度"}
    require(t == {2022:(34500,35294),2023:(54500,36678),2024:(57500,52405)}, "Group table")
    require([t[y][0]-t[2022][0] for y in (2023,2024)] ==
            [read(audit("anju"))[k] for k in ("design_t_per_year","later_built_t_per_year")], "Sizing")
    panel = rows(home/"第一阶段交付_20261217/联合观察.csv", read(FIRST)["local_sha256"]["联合观察.csv"])
    route = [r for r in panel if r["sc_t"]]
    require([r["month"] for r in route] == months("2023-01","2025-09") and
            read(PREV)["primary"]["report_pairs"]==len(route)-1, "Frozen coverage")
    return t, route, timing, evidence


def service(lag, weights, delta, horizon):
    """One start; unproductive before commissioning. No steady state assumed."""
    require(lag>=1 and 0<=delta<1 and horizon>0, "Clock")
    require(all(0<g<=1 for g in weights) and list(weights)==sorted(weights), "Ramp ordering")
    p = replace(Parameters(), construction_lag=lag, ramp_weights=tuple(weights), depreciation=delta)
    state = State(np.zeros(len(p.shock_scales)), 0., 0., 0., 0., np.zeros(lag-1),
                  np.zeros(len(weights)), np.zeros(4), np.zeros(3), 0.)
    choice = SimpleNamespace(q=0., inventory=0., commitment=0., next_bonds=np.zeros(4),
                             positions=np.zeros(3), forward=0.)
    values = []
    for h in range(horizon):
        age = h-lag
        g = weights[age] if 0<=age<len(weights) else 1.
        direct = 0. if age<0 else (1-delta)**age*g
        close(direct, effective_capacity(state,p), 1e-12)
        values.append(direct)
        choice.investment = float(h==0)
        state = next_state(state,choice,np.zeros_like(state.z),p)
    return values


def clocks(timing):
    joint, lines = [], set()
    for row in timing:
        rule = row["second_convention"]
        a,b,slack = (int(row[k]) for k in ("L1","L2","full_by_month_slack"))
        # No equal-split assumption. June = 15 and October = 19 from March 2021.
        first = set(range(16-a,20+slack-a))
        second = set(range(20+slack-b))
        both = first & second
        require(len(both)==int(row["common_R_count"]), "Two-line replay")
        for label, lag, domain in (("first",a,first),("second",b,second)):
            for r in domain:
                lines.add((rule,slack,label,lag,r))
        for start,(version,ends) in product(CFG["anjufirst"],CFG["fullsets"].items()):
            ages = {gap(start,end) for end in ends}
            joint.append(dict(yx_rule=rule, slack=slack, first=a, second=b,
                              necessary_start_separation=b-a, anju_first=start, end_source=version,
                              first_min=min(first), first_max=max(first), second_max=max(second),
                              common_yx=len(both), common_three=len(both & ages),
                              common_ages="|".join(str(x) for x in sorted(both & ages))))
    return joint, sorted(lines)


def profiles(lines):
    scenarios, summaries = [], []
    p = Parameters()
    cases = {("yx",lag,r) for _,_,_,lag,r in lines}
    cases.add(("synthetic",p.construction_lag,p.ramp_length))
    H = max(CFG["horizons"])
    for case,l,r in sorted(cases):
        g = p.ramp_weights if case=="synthetic" else tuple((j+1)/(r+1) for j in range(r))
        for label in CFG["exit"]:
            if case=="synthetic" and label!="synthetic":
                continue
            d = EXIT[label]
            v = service(l,g,d,H)
            for h in CFG["horizons"]:
                lo = fsum((1-d)**k for k in range(r,h-l))
                hi = fsum((1-d)**k for k in range(h-l))
                example = fsum(v[:h])
                if case=="synthetic":
                    lo = hi = example
                require(lo-TOL <= example <= hi+TOL, "Cumulative service")
                scenarios.append(dict(case=case, L=l, R=r, exit=label, horizon=h, lower=lo,
                                      upper=hi, illustration=example))
    for (rule,label),exit_key,h in product(sorted({(x[0],x[2]) for x in lines}),CFG["exit"],CFG["horizons"]):
        idx = {(l,r) for k,s,j,l,r in lines if (k,s,j)==(rule,0,label)}
        use = [z for z in scenarios if z["case"]=="yx" and z["exit"]==exit_key and z["horizon"]==h
               and (z["L"],z["R"]) in idx]
        summaries.append(dict(yx_rule=rule,line=label,exit=exit_key,horizon=h,combinations=len(use),
                              infimum=min(s["lower"] for s in use), supremum=max(s["upper"] for s in use)))
    return scenarios,summaries


def annual_limits(t):
    output = []
    for year,(size,q) in sorted(t.items()):
        for first in (["old"] if year==2022 else ["2023-10-26","2023-12-21"]):
            for clock in ("whole_months","calendar_days"):
                if year==2022:
                    share=0.
                elif year==2024:
                    share=1.
                elif clock=="whole_months":
                    share=(13-int(first[5:7]))/12
                else:
                    share=(date(2024,1,1)-date.fromisoformat(first)).days/365
                for new in ([20000,23000] if year==2024 else [size-t[2022][0]]):
                    ceiling=t[2022][0]+new*share
                    output.append(dict(year=year,first=first,clock=clock,new=new,maximum=ceiling,
                                       min_outside=max(0.,q-ceiling),min_fraction=max(0.,1-ceiling/q),
                                       new_weight_needed=(q-t[2022][0])/(new*share) if new else None))
    return output

def project_matrix(dates,first,end,delta):
    """Column r is the full-weight tail, columns before it are unrestricted ramp ages."""
    r = gap(first,end)
    require(r>=1, "Positive observed ramp duration")
    A = np.zeros((len(dates),r+1))
    for i,m in enumerate(dates):
        if m >= first:
            age = gap(first,m)
            A[i,min(age,r)] = (1-delta)**age
    return A


def route_constraints(points,low,high,delta):
    """Eliminate unknown fleet K. Its residual survives and may increase without bound."""
    n = len(low)
    require(np.all(low<=high) and min(low)>0, "Capacity intervals")
    i,j = np.triu_indices(n,1)
    s = (1-delta)**(j-i)
    matrix = np.vstack((points,points[j]-s[:,None]*points[i]))
    rhs = np.r_[high,high[j]-s*low[i]]
    return matrix[:,:-1],rhs-matrix[:,-1]


def check_residual(points,x,low,high,delta):
    known = points @ np.r_[x,1.]
    other = 0.
    err = 0.
    for a,b,z in zip(low,high,known):
        other = max(0.,(1-delta)*other,a-z)
        err = max(err,(other+z-b)/b)
    return err


def solve(A,b,c):
    """All decision variables nonnegative. Last weight capped separately by a row."""
    res = linprog(c,A_ub=A,b_ub=b,bounds=(0,None), method="highs",
                  options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    if res.status==2:
        return None
    require(res.success,res.message)
    y=res.ineqlin.marginals
    err=max(0.,np.max(A@res.x-b), np.max(-res.x), np.max(y),np.max(y@A-c),abs(y@b-res.fun))
    require(err<TOL, "Primal/dual mismatch")
    return res.x,float(err)


def interior(A,b):
    n=A.shape[1]
    # All unrestricted ramp weights in (0,1), weakly increasing.
    W=np.vstack([np.c_[A,np.zeros(len(b))],np.r_[-1.,np.zeros(n-1),1.],np.r_[np.zeros(n-1),1.,1.]])
    ans=solve(W,np.r_[b,0.,1.],np.r_[np.zeros(n),-1.])
    return 0. if ans is None else float(ans[0][-1])


def fit(t,route,first,end,label):
    d=EXIT[label]
    dates=[r["month"] for r in route]
    power=project_matrix(dates,first,end,d)
    n=power.shape[1]-1
    observed=np.array([float(r["sc_t"]) for r in route])
    rates=np.array([float(r["sc_pct"]) for r in route])
    low, high = observed*100/(rates+.5),observed*100/(rates-.5)
    points=power*(20000/12)
    P,q=route_constraints(points,low,high,d)
    base=np.eye(n)-np.eye(n,k=1)
    cap=np.r_[np.zeros(n-1),1.]
    A=np.vstack([base,P/2000])
    b=np.r_[cap,q/2000]
    slack=interior(A,b)
    require(slack>TOL, "No feasible residual fleet with strict weights")
    annual=np.array([power[[m[:4]==str(yr) for m in dates]].sum(axis=0)/12 for yr in (2023,2024)])
    need=np.array([t[yr][1] for yr in (2023,2024)],dtype=float)
    linear=np.arange(1,n+1)/(n+1)
    reports=[]
    checks=[]
    for j,(C,D) in enumerate([(base,cap),(A,b)]):
        tag="route" if j else "free"
        common=dict(first=first,full=end,exit=label,R=n,condition=tag)
        def check(solution):
            x,err=solution
            checks.append(err)
            if j:
                v=check_residual(points,x[:n],low,high,d)
                require(v<TOL,"Residual fleet path")
                checks.append(v)
            return x
        lo=check(solve(C,D,np.ones(n)/n))
        hi=check(solve(C,D,-np.ones(n)/n))
        for nameplate in (20000,23000):
            # A 23k level is only a 2024 sensitivity. It is never used for 2023 or the route data.
            exposure=annual*np.array([20000.,nameplate])[:,None]
            M=-exposure[:,:-1]/need[:,None]
            h=(t[2022][0]+exposure[:,-1]-need)/need
            E=np.vstack([C,M])
            f=np.r_[D,h]
            strict=interior(E,f)
            # Minimum uniform bridge in fractions of each year's production and in tonnes.
            def extra(unit):
                W=np.vstack([np.c_[C,np.zeros(len(D))],np.c_[M,-unit]])
                x=check(solve(W,f,np.r_[np.zeros(n),1.]))
                z=np.maximum(0.,need-t[2022][0]-exposure@np.r_[x[:n],1.])
                close(max(z/(need*unit)),x[-1],1e-8)
                return float(x[-1])
            minimum=extra(np.ones(2))
            tonne=extra(10000/need)*10000
            weights=[None,None]
            if strict>TOL:
                for k,s in enumerate((1,-1)):
                    result=check(solve(E,f,s*annual[1,:-1]))
                    weights[k]=float(annual[1]@np.r_[result,1.])
            lin_need=need-t[2022][0]-exposure@np.r_[linear,1.]
            reports.append(dict(**common,new_2024=nameplate,route_slack=slack if j else None,
                average_min=float(lo.mean()),average_max=float(hi.mean()),
                linear_route_ok=bool(np.max(C@linear-D)<=TOL),
                annual_strict_ok=bool(strict>TOL),strict_slack=strict,
                extra_share=minimum,extra_tonnes=tonne,
                service24_min=weights[0],service24_max=weights[1],
                linear_extra23=float(max(0,lin_need[0])), linear_extra24=float(max(0,lin_need[1]))))
    return reports, max(checks)


def build(home):
    t,route,timing,evidence=inputs(home)
    joint,lines=clocks(timing)
    service_table,summary=profiles(lines)
    bounds=annual_limits(t)
    tests,errors=[],[]
    for start,ends,label in product(CFG["anjufirst"],CFG["fullsets"].values(),CFG["exit"]):
        for end in ends:
            rn,err=fit(t,route,start,end,label)
            tests.extend(rn)
            errors.append(err)
    overlap=[]
    for rule,slack,start,version in sorted({(s["yx_rule"],s["slack"],s["anju_first"],s["end_source"]) for s in joint}):
        block=[s for s in joint if (s["yx_rule"],s["slack"],s["anju_first"],s["end_source"])==
               (rule,slack,start,version)]
        overlap.append(dict(yx_rule=rule,slack=slack,anju_first=start,end_source=version,
                            pairs=len(block),yx_possible=sum(bool(s["common_yx"]) for s in block),
                            joint_possible=sum(bool(s["common_three"]) for s in block),
                            common_ages=sorted({int(i) for s in block for i in s["common_ages"].split("|") if i})))
    groups=[]
    for first,nominal,condition in product(CFG["anjufirst"],(20000,23000),("free","route")):
        sample=[z for z in tests if (z["first"],z["new_2024"],z["condition"])==(first,nominal,condition)]
        groups.append(dict(first=first,new_2024=nominal,condition=condition,cases=len(sample),
            annual_strict=sum(s["annual_strict_ok"] for s in sample),
            linear_ok=sum(s["linear_route_ok"] for s in sample),
            linear_ok_annual=sum(s["linear_route_ok"] and max(s["linear_extra23"],s["linear_extra24"])<TOL
                                 for s in sample),
            share_range=[op(z["extra_share"] for z in sample) for op in (min,max)],
            ton_range=[op(z["extra_tonnes"] for z in sample) for op in (min,max)]))
    result=dict(pages=evidence, timing=overlap, annual=bounds, tests=groups,
                service=summary, synthetic=[x for x in service_table if x["case"]=="synthetic"],
                max_residual=max(errors), structural_fit=False, equilibrium_comparison=False,
                observed_subcontracting=False, company_totals_include_external_processing=True)
    return result, {"项目条件交集.csv":joint,"单位开工服务.csv":service_table,"分线服务范围.csv":summary,
                    "集团年产上限检验.csv":bounds,"安居爬坡约束.csv":tests}
