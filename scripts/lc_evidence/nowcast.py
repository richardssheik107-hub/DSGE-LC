"""Recursive first-vintage nowcasts with a strictly common spot-price baseline."""

from calendar import monthrange
from datetime import date, timedelta
from itertools import product
from math import log, sqrt
from statistics import mean, median

import numpy as np
from .record import HERE, VERIFY, close, mapped, months, read, require, rows

PLAN=HERE/"nowcast_scope.json"
S=read(PLAN)
GRID=months(*S["calendar"])
PHASE=VERIFY/"lc_evidence_phase1_20261217.json"
SUP=VERIFY/"lc_evidence_supplement_20261217.json"
PRIMARY=S["primary"]
TOL=S["tol"]
FILES=[HERE/"nowcast.py",PLAN,PHASE,SUP]
KEYS=["quote","price","regression","controls"]


def sign(x):
    return int(x>TOL)-int(x < -TOL)


def load(home):
    reg=read(PHASE)["local_sha256"]
    def get(name):
        return rows(home/"第一阶段交付_20261217"/name,reg[name])
    prior=mapped(get("已发布前值.csv"),"month")
    targets=mapped(get("首报目标.csv"),"month")
    main=mapped(get("待核同日报价.csv"),"month")
    pairs=get("合约配对.csv")
    require(list(prior)==list(targets)==list(main)==GRID,"First-release calendar")
    available=[]
    for quote in S["quotes"]:
        ts=mapped([r for r in pairs if r["method"]==quote],"month")
        require(list(ts)==GRID,"Paired contracts")
        for i,m in enumerate(GRID):
            q,t,x=ts[m],targets[m],prior[m]
            if i:
                prev=targets[GRID[i-1]]
                require(x["previous"]==GRID[i-1] and x["prior_stamp"]==prev["published_at"],"Lag vintage")
                close(float(x["prior_mom_pct"]),float(prev["first_mom_pct"]))
            require(t["published_at"]==q["release_stamp"] or
                    (m=="2024-08" and t["published_at"]=="2024-09-06 16:28"
                     and q["release_stamp"]=="2024-09-06"),"Target timestamp")
            if q["status"]!="matched":
                require(quote=="30d" and m=="2024-02" and q["status"]=="no_session_in_27_33","Unexpected hole")
                continue
            d=date.fromisoformat(q["date"])
            cutoff=d+timedelta(days=1)
            release=date.fromisoformat(t["published_at"][:10])
            require(x["prior_stamp"][:10]<q["date"] and cutoff<release and q["date"][:7]==m, "Lookahead")
            require(q["before_release"]=="True" and int(q["days"])>0,"Date alignment")
            if quote=="10th":
                require(x["day"]==main[m]["day"]==q["date"] and main[m]["contract"]==q["contract"],"Date")
                for key in ["spot","close","settle"]:
                    close(float(main[m][key]),float(q[key]))
            days=lambda z:monthrange(*map(int,z.split("-")))[1]
            available.append(dict(i=i,quote=quote,month=m,contract=q["contract"],day=q["date"],
                cutoff=cutoff.isoformat(),release=t["published_at"],prev=x["previous"],
                prior_release=x["prior_stamp"],lead=(release-cutoff).days,
                month_end=release>date(d.year,d.month,days(m)),actual=float(t["first_mom_pct"]),
                lag=float(x["prior_mom_pct"]),logspot=log(float(q["spot"])),
                close=log(float(q["close"])/float(q["spot"])),settle=log(float(q["settle"])/float(q["spot"])),
                length=log(days(m)/days(x["previous"]))))
    require(len(available)==41,"Coverage")
    return available


def forecast(training,point,fields,rule):
    require(len(training)>=6 and max(t["release"][:10] for t in training)<point["cutoff"],"Unreleased label")
    require(all(t["i"]<point["i"] and t["cutoff"]<point["cutoff"] for t in training),"Training order")
    X=np.array([[row[k] for k in fields] for row in training],float)
    y=np.array([r["actual"] for r in training])
    mu,sd=X.mean(axis=0),X.std(axis=0)
    require(np.all(sd>0),"Degenerate predictor")
    z=(X-mu)/sd
    test=(np.array([point[k] for k in fields])-mu)/sd
    require(np.linalg.matrix_rank(z)==len(fields),"Rank")
    if rule=="ridge":
        z=np.vstack((z,np.eye(len(fields))))
        resid=np.r_[y-y.mean(),np.zeros(len(fields))]
    else:
        require(rule=="ols","Regression")
        resid=y-y.mean()
    beta=np.linalg.lstsq(z,resid,rcond=None)[0]
    pred=float(y.mean()+test@beta)
    require(np.isfinite(pred),"Nonfinite forecast")
    return pred,float(beta[-1]/sd[-1]),float(np.linalg.cond(z))


def run(panel,spec,omit="",linked=False):
    def keep(x):
        return (x["quote"]==spec["quote"] and x["month"]!=omit and (not linked or x["prev"]!=omit))
    data=[r for r in panel if keep(r)]
    fields=["lag","logspot"]+(["length"] if spec["controls"]=="calendar" else [])
    record=[]
    for p in data:
        if p["i"]<min(S["initial_months"]) or (omit and p["i"]<PRIMARY["initial"]):
            continue
        train=[x for x in data if x["i"]<p["i"] and x["release"][:10]<p["cutoff"]]
        base,_,c=forecast(train,p,fields,spec["regression"])
        plus,beta,k=forecast(train,p,fields+[spec["price"]],spec["regression"])
        target=p["actual"]
        y=[x["actual"] for x in train]
        record.append(dict(**spec,i=p["i"],month=p["month"],day=p["day"],contract=p["contract"],
            cutoff=p["cutoff"],published=p["release"],last_train=train[-1]["release"],lead=p["lead"],
            n_train=len(train),month_end=p["month_end"],actual=target,base=base,plus=plus,
            base_error=abs(base-target),plus_error=abs(plus-target),gain=abs(base-target)-abs(plus-target),
            base_direction=sign(base)==sign(target),plus_direction=sign(plus)==sign(target),
            mean=mean(y),median=median(y),lag=p["lag"],zero=0.,basis_coefficient=beta,
            condition_base=c,condition_plus=k))
    return record


def metrics(obs):
    require(obs and len({r["month"] for r in obs})==len(obs),"One score per month")
    x=[r["gain"] for r in obs]
    info=dict(n=len(x),first=obs[0]["month"],last=obs[-1]["month"],gain=mean(x),median_gain=median(x),
              wins=sum(sign(t)>0 for t in x),ties=sum(sign(t)==0 for t in x),losses=sum(sign(t)<0 for t in x))
    for k in ("base","plus","zero","lag","mean","median"):
        err=[r[k]-r["actual"] for r in obs]
        info[k+"_mae"]=mean(abs(e) for e in err)
        info[k+"_rmse"]=sqrt(mean(e*e for e in err))
        info[k+"_hits"]=sum(sign(r[k])==sign(r["actual"]) for r in obs)
    close(info["base_mae"]-info["plus_mae"],info["gain"])
    return info


def build(home):
    data=load(home)
    outcomes, summaries=[],[]
    spec={k:PRIMARY[k] for k in KEYS}
    common={p["month"] for p in data if p["quote"]=="30d"}
    for args in product(S["quotes"],S["prices"],S["regressions"],S["controls"]):
        model=dict(zip(KEYS,args))
        block=run(data,model)
        outcomes.extend(block)
        for n in S["initial_months"]:
            observations=[r for r in block if r["i"]>=n]
            summaries.append(dict(**model,initial=n,scope="all",**metrics(observations)))
            if n==PRIMARY["initial"]:
                for key,subset in [("month_end_unknown",[r for r in observations if r["month_end"]]),
                                   ("both_quotes",[r for r in observations if r["month"] in common])]:
                    summaries.append(dict(**model,initial=n,scope=key,**metrics(subset)))
    core=[r for r in outcomes if all(r[k]==v for k,v in spec.items()) and r["i"]>=PRIMARY["initial"]]
    require(len(core)==9,"Nine scored months")
    primary=metrics(core)
    omitted,details=[],[]
    for method,dates in [("score",[r["month"] for r in core]), ("observation",GRID),
                         ("release",[data[0]["prev"],*GRID])]:
        for m in dates:
            if method=="score":
                block=[r for r in core if r["month"]!=m]
            else:
                block=run(data,spec,m,method=="release")
            excluded="|".join(x["month"] for x in core if not any(z["month"]==x["month"] for z in block))
            omitted.append(dict(action=method,removed=m,excluded=excluded,**metrics(block)))
            details.extend([dict(action=method,removed=m,**r) for r in block])
    sensitivity=[]
    for method in ("score","observation","release"):
        part=[v for v in omitted if v["action"]==method]
        lo,hi=(op(part,key=lambda z:z["gain"]) for op in (min,max))
        sensitivity.append(dict(action=method,checks=len(part),lowest=lo["gain"],low_month=lo["removed"],
                               highest=hi["gain"],high_month=hi["removed"],positive=sum(v["gain"]>TOL for v in part)))
    def selected(scope="all",**changes):
        desired={**PRIMARY,**changes,"scope":scope}
        item,=[v for v in summaries if all(v[k]==n for k,n in desired.items())]
        return item["gain"]
    check=dict(primary=primary["gain"],settlement=selected(price="settle"),common=selected("both_quotes"),
               alternative=selected("both_quotes",quote="30d"),calendar=selected(controls="calendar"),
               ridge=selected(regression="ridge"),worst_score=sensitivity[0]["lowest"],
               worst_release=sensitivity[2]["lowest"])
    result=dict(primary=primary,visibility="conditional_next_calendar_day",
                support={"10th":21,"30d":20,"missing_alternate":"2024-02"},
                release_lead=[f(r["lead"] for r in core) for f in (min,max)],
                summary=summaries,checks=check,robust_gain=bool(min(check.values())>TOL),
                influence=sensitivity,prospective=False,identified_structural_shock=False,
                additional_information="log(futures/same-day nominal spot) only")
    return result,{"首次公告与日期.csv":data,"逐月判断.csv":outcomes,"评分汇总.csv":summaries,
                   "去除月份检验.csv":omitted,"敏感性逐次判断.csv":details}
