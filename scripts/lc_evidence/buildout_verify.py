"""Independent replay. Keep all residual monthly capacities as explicit LP variables."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import HERE, VERIFY, close, digest, months, read, require, rows


def problem(panel, case, delta):
    n = len(panel)
    first = next(i for i,r in enumerate(panel) if r["month"]==case["first"])
    maturity = next(i for i,r in enumerate(panel) if r["month"]==case["full"])
    R = maturity-first
    require(R==int(case["R"]), "Age")
    # x consists of R pre-full weights, the unit mature weight, residual plant levels in kt and a bridge.
    d = R+n+2
    e = np.eye(d)
    monthly = np.zeros((n,d))
    for i in range(first,n):
        monthly[i]=e[min(i-first,R)]*(1-delta)**(i-first)/12
    limits = [(0,1)]*R + [(1,1)] + [(0,None)]*(n+1)
    pairs = [(e[k]-e[k+1],0.) for k in range(R)]
    if case["condition"]=="route":
        for i,v in enumerate(panel):
            lo,hi=[float(v["sc_t"])/10/(float(v["sc_pct"])+x) for x in (.5,-.5)]
            cap=monthly[i]*20+e[R+1+i]
            pairs.extend([(cap,hi),(-cap,-lo)])
            if i:
                pairs.append(((1-delta)*e[R+i]-e[R+1+i],0.))
    def lp(cost, restrictions):
        lhs,rhs=zip(*(pairs+restrictions))
        r=linprog(cost,A_ub=lhs,b_ub=rhs,bounds=limits,method="highs",
                  options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        require(r.success,r.message)
        return r.fun
    for s,field in [(1,"average_min"),(-1,"average_max")]:
        close(float(case[field]),s*lp(s*e[:R].mean(axis=0),[]))
    # Production from Table 5-33 in kt. The old line is replaced so its ceiling is constant.
    sums=[sum(v for r,v in zip(panel,monthly) if r["month"].startswith(str(y))) for y in (2023,2024)]
    q=[36.678,52.405]
    need=[(34.5-q[0]),(34.5-q[1])]
    firms=[-20*sums[0], -float(case["new_2024"])/1000*sums[1]]
    for field,c in [("extra_share",q),("extra_tonnes",[1.,1.])]:
        val=lp(e[-1],[(a-k*e[-1],b) for a,k,b in zip(firms,c,need)])
        close(float(case[field]),val*(1000 if field=="extra_tonnes" else 1),1e-6)
    linear=np.r_[(np.arange(R)+1)/(R+1),1.,np.zeros(n+1)]
    for i in range(2):
        close(float(case[f"linear_extra{23+i}"]),max(0.,firms[i]@linear-need[i])*1000,1e-6)
    # Positive separation of all ramp weights from both endpoints is required.
    interior=lp(-e[-1],list(zip(firms,need))+[(e[-1]-e[0],0.),(e[-1]+e[R-1],1.)]) if (
        float(case["extra_share"])<1e-9) else 0.
    require((interior < -1e-7)==(case["annual_strict_ok"]=="True"), "Open weight test")
    if interior < -1e-7:
        for s,field in [(1,"service24_min"),(-1,"service24_max")]:
            close(float(case[field]),s*lp(s*sums[1],list(zip(firms,need))))
    return 4+int(float(case["extra_share"])<1e-9)+2*int(interior < -1e-7)


def verify(home,out):
    rec=read(VERIFY/"lc_evidence_buildout_20261217.json")
    require(read(out/"audit.json")==rec and
            all(digest(out/k)==v for k,v in rec["local_sha256"].items()), "Replay files")
    cfg=read(HERE/"capacity_scope.json")["depreciation"]
    panel=rows(home/"第一阶段交付_20261217/联合观察.csv",
               read(VERIFY/"lc_evidence_phase1_20261217.json")["local_sha256"]["联合观察.csv"])
    panel=[r for r in panel if r["month"]>="2023-01"]
    require([r["month"] for r in panel]==months("2023-01","2025-09"), "Dates")
    cases=rows(out/"安居爬坡约束.csv")
    comparisons=sum(problem(panel,row,cfg[row["exit"]]) for row in cases)
    steps=rows(out/"阶跃极限检验.csv")
    for z in steps:
        half=float(z["half_pp"])
        d=cfg[z["exit"]]
        # One extra step in availability; propagate the least residual stock month by month.
        for diff in (0.,.1):
            residual,unit,alive=0.,float(z["max_annual_t"])+diff,0.
            valid=True
            for row in panel:
                q,u=float(row["sc_t"]),float(row["sc_pct"])
                alive=1. if row["month"]==z["first"] else alive*(1-d)
                visible=alive*unit/12 if row["month"]>=z["step"] else 0.
                residual=max((1-d)*residual,q*100/(u+half)-visible)
                valid &= residual+visible <= q*100/(u-half)+1e-7
            require(valid==(diff==0.),"Capacity support endpoint")
    service=rows(out/"单位开工服务.csv")
    for x in service:
        L,R,h=[int(x[k]) for k in ("L","R","horizon")]
        v=[0.,0.,0.]
        for j in range(max(0,h-L)):
            a=(1-cfg[x["exit"]])**j
            if x["case"]=="synthetic":
                weights=[(.45,.8,1.)[min(j,2)]]*3
            else:
                weights=[float(j>=R),1.,min(1.,(j+1)/(R+1))]
            v=[x0+y*a for x0,y in zip(v,weights)]
        for key,value in zip(["lower","upper","illustration"],v):
            close(float(x[key]),value)
    return dict(project_cases=len(cases),independent_LPs=comparisons,
                vertex_boundaries=len(steps),service_cases=len(service))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    print(verify(args.home,args.out))
