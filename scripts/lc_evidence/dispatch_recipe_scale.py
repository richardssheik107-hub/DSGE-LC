"""#928. Audit signed D shock scales against historical industrial proxies."""
import argparse
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from . import dispatch_industry_archive as archive, dispatch_industry_days as days
from . import dispatch_dated_inputs as d, dispatch_forecast_inputs as info
from . import emp_costscale as cost, live_demand as demand, emp_inputs_panel as quotes
from .record import ROOT, VERIFY, digest, fingerprints, read, require, rows, write_json

REG = ROOT/"references/lc_evidence_dispatch_recipe_scale_20261230.json"
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*archive.FILES,*days.FILES,*info.FILES,*d.FILES,
                            *cost.FILES,*demand.FILES,*quotes.FILES,
                            cost.OUT,demand.OUT,REG,Path(__file__).resolve(),
                            ROOT/"docs/928_lc_dispatch_recipe_scale.md",
                            ROOT/"tests/test_lc_dispatch_recipe_scale.py"]))
EPS = 1e-10
CUT = "2024-07"
CORE_FIELDS = ("month","ore","lfp","cpi","days")
SEGMENTS = {"train": slice(0,54), "holdout": slice(54,None)}
KINDS = ("main","seasonal","intercept")


def settings(study,edition):
    t,*_=d.solver.prepare(study/'交付与存量_20261226',"i1_near",edition)
    m=t.m
    names=m.p.shock_names
    x=dict(lfp=dict(rho=float(m.p.shock_persistence[0]), scale=float(m.primitive[0]),
                    kernel=[m.now,m.later,m.end],now=float(m.p.shock_scales[0])),
           ore=dict(rho=float(m.p.shock_persistence[1]),scale=float(m.p.shock_scales[1]),
                    kernel=[1.],now=float(m.p.shock_scales[1])))
    claims=read(VERIFY/"lc_evidence_emp_costscale_20261225.json")
    demand_scale=.19243170364282894
    ore_scale=.1569657923951259
    require(claims["settings"]["composite"]["sigma"]==ore_scale,
            "Original #344 posted scale")
    require(names[:2]==("z_omega","z_m") and x["lfp"]==dict(rho=.8,scale=demand_scale,
                                                           kernel=[1,0,0],now=demand_scale)
            and x["ore"]==dict(rho=.75,scale=ore_scale,kernel=[1.],now=ore_scale),
            "Original D one-shot innovations from #384 and #344")
    same=np.asarray(m.eps)
    require(same.shape==(16,4) and set(map(tuple,same[:,:4]))==
            {(a,b,c,e) for a in (-1,1) for b in (-1,1) for c in (-1,1) for e in (-1,1)},
            "Original independent balanced discrete innovations")
    return x


def filter_level(z,rho):
    return z[1:]-rho*z[:-1]


def deterministic(m,calendar,kind):
    x=np.ones((len(m),1))
    if kind=="intercept":
        return x
    mm=np.array([int(s[-2:]) for s in m])
    x=np.c_[x,np.arange(len(m))/12.,mm[:,None]==np.arange(2,13)]
    if kind=="seasonal":
        return x
    z=np.array([(calendar[s]["work"],calendar[s]["spring"],calendar[s]["days"]) for s in m])
    return np.c_[x,np.log(z[:,0]/z[:,2]),z[:,1]/z[:,2]]


def exact_filter(kernel,n):
    k=np.asarray(kernel)
    K=np.zeros((n,n+len(k)-1))
    for i in range(n):
        K[i,i:i+len(k)]=k[::-1]
    bands=np.array([k[:len(k)-l]@k[l:] for l in range(len(k))])
    gap=abs(np.arange(n)[:,None]-np.arange(n)[None,:])
    v=np.zeros((n,n))
    for j,r in enumerate(bands):
        v[gap==j]=r
    np.testing.assert_allclose(v,K@K.T,atol=EPS,rtol=0.)
    return K,v


def fit(x,X,rho,n,weights,amp):
    u=filter_level(x,rho)
    Z=filter_level(X,rho)
    z=Z[:n]
    q,t=np.linalg.qr(z,mode="reduced")
    require(np.linalg.matrix_rank(z)==z.shape[1],"Registered deterministic columns are independent")
    b=np.linalg.solve(t,q.T@u[:n])
    b2=np.linalg.lstsq(z,u[:n],rcond=None)[0]
    np.testing.assert_allclose(b,b2,rtol=0.,atol=EPS)
    R=np.eye(len(u))
    R[:,:n]-=Z@np.linalg.solve(t,q.T)
    e=u-Z@b
    np.testing.assert_allclose(e,R@u,rtol=0.,atol=EPS)
    require(np.max(abs(z.T@e[:n]))<EPS and np.max(abs(R[:n,n:]))<EPS,"Only prior observations fit")
    K,V=exact_filter(weights,len(u))
    A=R@K
    cov=A@A.T
    np.testing.assert_allclose(cov,R@V@R.T,rtol=0.,atol=EPS)
    sup=amp*np.abs(A).sum(1)
    return e,cov,sup,b


def lag_ratio(a,k):
    return float(a[k:]@a[:-k]/(a@a))


def measures(e,V,sup,amp):
    pos=e[e>EPS]
    neg=-e[e< -EPS]
    n=len(e)
    d=np.diag(V)
    rms=np.sqrt(np.mean(e**2))
    expected=amp*np.sqrt(d.mean())
    drift=e.mean()
    u=e-drift
    var=(u@u)/n
    return dict(n=n, mean=float(drift), sd=float(np.std(e,ddof=1)), rms=float(rms),
                D_rms=float(expected), ratio=float(rms/expected), amplitude_equivalent=float(rms/expected*amp),
                residual_gt_D_envelope=int((abs(e)>sup+EPS).sum()),
                D_envelope=[float(sup.min()),float(sup.max())],
                count=[len(neg),n-len(pos)-len(neg),len(pos)],
                median_abs=[float(np.median(neg)) if len(neg) else None,
                            float(np.median(pos)) if len(pos) else None],
                max_abs=[float(neg.max()) if len(neg) else None,float(pos.max()) if len(pos) else None],
                skew=float(np.mean(u**3)/var**1.5) if var else None,
                residual_lag=[lag_ratio(e,k) for k in (1,2)],
                D_lag=[float(np.diagonal(V,offset=k).sum()/d.sum()) for k in (1,2)])


def dated_checks(calendar,clock,m):
    census={r["month"]:r for r in rows(archive.NBS) if r["series"]=="CPI" and r["measure"]=="mom"}
    dates={}
    for period in m:
        pri=clock[period]["day"]
        index=list(archive.DATES).index(period)
        following=archive.DATES[index+1] if index+1<len(archive.DATES) else "2025-10"
        nxt=clock[following]["day"]
        end=date.fromisoformat(f"{period}-{calendar[period]['days']:02}").isoformat()
        release=census[period]["release_date"]
        require(pri<end<release, "A completed monthly mean and real CPI are never D10 inputs")
        dates[period]=dict(D10=pri,month_end=end,cpi=release,following_D10=nxt,
                           strict_CPI_before_next=release<nxt,
                           by_date_CPI_before_or_at_next=release<=nxt)
    vintage=archive.SMM.split(" ")[1]
    return dict(dates=dates,n=len(m),cpi_before_same=sum(r["cpi"]<r["D10"] for r in dates.values()),
                cpi_before_next=sum(r["strict_CPI_before_next"] for r in dates.values()),
                cpi_same_next=sum(r["cpi"]==r["following_D10"] for r in dates.values()),
                vintage=vintage,
                snapshot_before_same=sum(vintage<r["D10"] for r in dates.values()),
                snapshot_before_next=sum(vintage<r["following_D10"] for r in dates.values()),
                partial_SC6_can_before_month_end=True,
                complete_LFP_first_releases_confirmed=0,
                complete_SC6_first_releases_confirmed=0)


def older_anchor(data):
    # #344 original SC6 view: pre-trend/seasonal controls removed.
    r=read(cost.DOC)
    cm=np.asarray(data["month"])
    mask=(cm>="2022-11")&(cm<="2024-04")
    u=filter_level(np.log((data["ore"]/data["cpi"])[mask]),.75)
    v=float(np.std(u,ddof=1))
    require(len(u)==17 and round(v,4)==.2102 and r["definition"].find("rho_m=0.75")>=0,
            "#344 pressure case is the same archived physical quote combination")
    last=read(demand.DESIGN)
    require(last["policy"]["primitive"]==.01,"#367 original primitive")
    return dict(quote344_prior_sd=v, months344=list(cm[mask]), demand367_primitive=last["policy"]["primitive"])


def edition(lab,ed):
    study = lab.parent.parent
    full,proof=archive.load(study,ed)
    params=settings(study,ed)
    keep={k:full[k] for k in CORE_FIELDS}
    cm=keep["month"]
    n=int((cm[1:]<=CUT).sum())
    require(n==54 and len(cm)-1-n==14 and cm[n]==CUT,"Exact training and 14 holdout")
    calendar=days.build()
    core=info._market_rows(study,ed)[0]
    exposure=dated_checks(calendar,core,list(cm[n+1:]))
    outcomes={"ore":np.log(keep["ore"]/keep["cpi"]),"lfp":np.log(keep["lfp"]/keep["days"])}
    output={}
    for k,x in outcomes.items():
        cfg=params[k]
        output[k]={}
        for spec in ("main","seasonal","intercept"):
            X=deterministic(cm,calendar,spec)
            e,V,sup,b=fit(x,X,cfg["rho"],n,cfg["kernel"],cfg["scale"])
            q={"train":measures(e[:n],V[:n,:n],sup[:n],cfg["scale"]),
               "holdout":measures(e[n:],V[n:,n:],sup[n:],cfg["scale"]) }
            output[k][spec]=dict(q, months=cm[1:].tolist(),
                                 residual=e.tolist(),hard_bound=sup.tolist(),coefficients=b.tolist(),
                                 columns=int(X.shape[1]))
    return dict(model=params, dates=exposure, scale_check=older_anchor(keep), output=output,
                archive=proof["sha256"]),full



def centered(e, V, amp):
    n=len(e)
    c=e-e.mean()
    H=np.eye(n)-np.ones((n,n))/n
    ref=H@V@H
    mean=e.mean()
    variance=c@c/n
    require(abs(e@e/n-mean**2-variance)<EPS,"RMSE decomposes into drift and dispersion")
    rms=np.sqrt(variance)
    rms_D=amp*np.sqrt(np.trace(ref)/n)
    return dict(rms=float(rms), D_rms=float(rms_D), mean_share=float(mean**2/(e@e/n)),
                centered_ratio=float(rms/rms_D),lag=[lag_ratio(c,j) for j in (1,2)],
                D_lag=[float(np.diagonal(ref,offset=j).sum()/np.trace(ref)) for j in (1,2)])


def stage_drift(data,config,calendar):
    panel={}
    for k,x in (("ore",np.log(data["ore"]/data["cpi"])),("lfp",np.log(data["lfp"]/data["days"]))):
        model=config[k]
        panel[k]={}
        for kind in KINDS:
            X=deterministic(data["month"],calendar,kind)
            e,V,_,_=fit(x,X,model["rho"],54,model["kernel"],model["scale"])
            panel[k][kind]={s:centered(e[sl],V[sl,sl],model["scale"]) for s,sl in SEGMENTS.items()}
    return panel


def daily_means(daily,FX,months):
    """Mean commodity marks, same-day weighted exchange, original and matched spot."""
    all_prices,matched = defaultdict(list),defaultdict(list)
    for day,(usd,spot) in sorted(daily.items()):
        month=day[:7]
        all_prices[month].append(spot)
        if day in FX:
            matched[month].append((usd,usd*FX[day],spot))
    joined=np.array([[fmean(col) for col in zip(*matched[m],strict=True)] for m in months])
    full=np.array([fmean(all_prices[m]) for m in months])
    return joined,full


def ingredients(study, data, proof):
    from scripts import verify_core_workbooks as v

    month=tuple(data["month"])
    books=read(archive.CORE)["sources"]
    path=study.parent.parent/"IC-DSGE"/"data"/books["smm"]["file_name"]
    book,source=v.load_source(path,"smm")
    daily={}
    try:
        require(source==books["smm"],"Same signed daily quote workbook and header")
        sheet=book[v.PRICE_SHEET]
        require(sheet["C3"].value=="碳酸锂（99.5%电池级/国产,元/吨）" and
                sheet["F3"].value=="锂辉石精矿（6%,CIF中国,美元/吨）",
                "Original domestic battery grade spot and SC6 USD CIF China")
        for row in sheet.iter_rows(min_row=4,max_col=6,values_only=True):
            dt=v.observation_date(row[1])
            if not dt:
                continue
            day=dt.strftime("%Y-%m-%d")
            if day[:7] in month:
                spot,usd=row[2],row[5]
                require(day not in daily and v.number(spot) and v.number(usd) and min(spot,usd)>0,
                        "One available same-date original quote")
                daily[day]=(usd,spot)
    finally:
        book.close()
    fxfile="usd_cny_cfets_pbc_daily.csv"
    sha=proof["cfets"][fxfile]
    FX={r["date"]:float(r["cny_per_usd"]) for r in rows(quotes.FX/fxfile,sha) if r["date"] in daily}
    require(len(daily)==1396 and len(FX)==1395 and set(daily)-set(FX)=={"2020-05-09"}
            and all(np.isfinite(x) and x>0 for x in FX.values()),"No filled daily FX or quote")
    xx,spot=daily_means(daily,FX,month)
    usd,cny,matched_spot=xx.T
    np.testing.assert_allclose(cny,data["ore"],rtol=1e-13,atol=1e-9)
    np.testing.assert_allclose(spot,data["p"],rtol=0.,atol=5.01e-7)
    base=np.column_stack((np.log(usd),np.log(cny/usd),-np.log(data["cpi"]),
                          np.log(data["p"]),np.log(matched_spot)))
    same=[archive.SMM,sha,source["sha256"]]
    return base,same


def covariance_parts(e, r):
    """Exact centered covariance identity, including shared deflator."""
    ore=e[:,:3]
    pos=e[:,3+r]
    lithium=np.column_stack((pos,e[:,2]))
    oc=ore-ore.mean(0)
    lc=lithium-lithium.mean(0)
    n=len(e)
    var=oc.T@oc/n
    cross=oc.T@lc/n
    ore_total=oc.sum(1)
    spot_total=lc.sum(1)
    scale=np.sqrt((ore_total@ore_total/n)*(spot_total@spot_total/n))
    correlation=float(ore_total@spot_total/n/scale)
    np.testing.assert_allclose(cross.sum()/scale,correlation,atol=EPS,rtol=0.)
    total_var=float((ore_total@ore_total)/n)
    np.testing.assert_allclose(var.sum(),total_var,atol=EPS,rtol=0.)
    return dict(correlation=correlation,usd_vs_nominal=float(np.corrcoef(ore[:,0],pos)[0,1]),
                corr_parts=(cross/scale).tolist(),var_parts=var.tolist(),
                actual_variance=total_var,actual_mean=float(ore.sum(1).mean()),
                mean_parts=ore.mean(0).tolist())


def dependence(lab, data, original):
    vals,source=ingredients(lab.parent.parent,data,original["archive"])
    X=deterministic(data["month"],days.build(),"main")
    m=original["model"]["ore"]
    zi=[]
    for x in vals.T:
        f,_,_,_=fit(x,X,m["rho"],54,m["kernel"],m["scale"])
        zi.append(f)
    e=np.asarray(zi).T
    original_e=np.asarray(original["output"]["ore"]["main"]["residual"])
    np.testing.assert_allclose(e[:,:3].sum(1),original_e,rtol=0.,atol=EPS)
    panels={name:{key:covariance_parts(e[sl],k) for k,key in enumerate(("main","matched"))}
            for name,sl in SEGMENTS.items()}
    return panels,dict(dates=data["month"][1:].tolist(),parts=e.tolist(),source=source,missing_fx=1)


def canonical(x):
    return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,
                             separators=(",", ":"),allow_nan=False).encode("utf8")).hexdigest()


def fileset():
    s=read(REG)
    require(s["id"]==928 and s["windows"]=={"train":["2020-01",CUT],"holdout":["2024-08","2025-09"]},
            "Frozen original chronology and registration")
    return canonical(fingerprints(FILES))


def receipt_paths(lab,spec):
    target=spec["prior"]
    hit=[p for p in lab.glob("*/*/*/签收.json") if p.resolve().is_relative_to(lab)
         and digest(p)==target["main"]]
    require(len(hit)==1,"Original privately signed proxy replay")
    root=hit[0].parent
    old={"drift":"漂移复核.json","plan":"登记.md","amendment":"更正登记.md",
         "main_script":"check.py","drift_script":"drift_check.py"}
    require(all(digest(root/name)==target[key] for key,name in old.items()),"Original design and results intact")
    new=[f for f in root.glob("*/登记.md") if f.resolve().is_relative_to(root.resolve())
         and digest(f)==target["independence_plan"]]
    require(len(new)==1,"Supplementary source check was registered")
    return hit[0],root/old["drift"],new[0].parent


def bundle(lab):
    lab=lab.resolve(strict=True)
    require(not lab.is_relative_to(ROOT),"Authorized archive outside repository")
    source=fileset()
    spec=read(REG)
    main,drift,dest=receipt_paths(lab,spec)
    old_body=read(main)
    expected={k:old_body[k] for k in ("model","dates","scale_check","output","archive")}
    found=[]
    for ed in "AB":
        actual,data=edition(lab,ed)
        require(actual==expected,"Exact old-stage data, projections and original D settings")
        centered_ = stage_drift(data,actual["model"],days.build())
        drift0=read(drift)["result"]
        for asset in ("ore","lfp"):
            for kind in KINDS:
                for stage in SEGMENTS:
                    x,y=centered_[asset][kind][stage],drift0[asset][kind][stage]
                    require(x.keys()==y.keys(),"Same prior drift fields")
                    for field in x:
                        np.testing.assert_allclose(x[field],y[field],rtol=0.,atol=EPS)
        summary,detail=dependence(lab,data,actual)
        found.append((summary,detail))
    require(found[0]==found[1] and fileset()==source,"Split calculations agree across original copies")
    linked,detail=found[0]
    output={}
    d0=read(drift)["result"]
    for series in ("ore","lfp"):
        output[series]={}
        for kind in KINDS:
            output[series][kind]={}
            for stage in SEGMENTS:
                r=expected["output"][series][kind][stage]
                z=d0[series][kind][stage]
                output[series][kind][stage] = dict(n=r["n"],rms=r["rms"],D_rms=r["D_rms"],drift=r["mean"],
                    centered_rms=z["rms"],centered_D=z["D_rms"],drift_share=z["mean_share"],
                    hard_outside=r["residual_gt_D_envelope"],sign_count=r["count"],
                    lag=r["residual_lag"],D_lag=r["D_lag"],centered_lag=z["lag"],centered_D_lag=z["D_lag"])
    dates=expected["dates"]
    visibility={k:dates[k] for k in
        ("n","cpi_before_same","cpi_before_next","snapshot_before_same","snapshot_before_next",
         "complete_LFP_first_releases_confirmed","complete_SC6_first_releases_confirmed")}
    aggregate=dict(model=expected["model"],scale=output,independence=linked,visibility=visibility,
                   matched_days=1395,unmatched_days=1)
    body=dict(id=928,source=source,aggregate=aggregate,aggregate_sha256=canonical(aggregate),
              private=canonical(detail),editions=2,model_solves=0)
    return body,detail,dest


def verify(value):
    require(set(value)=={"id","source","aggregate","aggregate_sha256","private","editions","model_solves"}
            and value["id"]==928 and value["source"]==fileset() and value["editions"]==2
            and value["model_solves"]==0 and len(bytes.fromhex(value["private"]))==32,
            "Portable receipt and exact source hashes")
    a=value["aggregate"]
    require(canonical(a)==value["aggregate_sha256"] and set(a)==
            {"model","scale","independence","visibility","matched_days","unmatched_days"},
            "Aggregate fingerprint")
    require(a["matched_days"]==1395 and a["unmatched_days"]==1 and a["visibility"]==
            dict(n=14,cpi_before_same=0,cpi_before_next=14,snapshot_before_same=0,snapshot_before_next=1,
                 complete_LFP_first_releases_confirmed=0,complete_SC6_first_releases_confirmed=0),
            "No fill or invented first release")
    require(a["model"]==dict(ore=dict(rho=.75,scale=.1569657923951259,kernel=[1.],now=.1569657923951259),
            lfp=dict(rho=.8,scale=.19243170364282894,kernel=[1,0,0],now=.19243170364282894)),
            "Contemporaneous original D parameters")
    require(set(a["scale"])=={"ore","lfp"},"Keep the proxy scopes separate")
    for z in a["scale"].values():
        require(set(z)==set(KINDS),"Registered deterministic controls")
        for q in z.values():
            require(set(q)==set(SEGMENTS),"Do not merge training and holdout")
            for stage,r in q.items():
                require(r["n"]==(54 if stage=="train" else 14) and sum(r["sign_count"])==r["n"]
                        and abs(r["rms"]**2-r["centered_rms"]**2-r["drift"]**2)<EPS
                        and 0<=r["hard_outside"]<=r["n"],"Metric identities")
    for label,g in a["independence"].items():
        require(label in SEGMENTS and set(g)=={"main","matched"},"Same-day overlap separately")
        for r in g.values():
            require(set(r)=={"correlation","usd_vs_nominal","corr_parts","var_parts","actual_variance",
                             "actual_mean","mean_parts"} and abs(r["usd_vs_nominal"])<=1
                    and abs(sum(r["mean_parts"])-r["actual_mean"])<EPS
                    and abs(np.asarray(r["corr_parts"]).sum()-r["correlation"])<EPS
                    and abs(np.asarray(r["var_parts"]).sum()-r["actual_variance"])<EPS,
                    "Exact overlap decomposition and centered covariance")
    return {k:a["scale"][k]["main"]["holdout"]["centered_rms"] for k in ("ore","lfp")}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--lab",type=Path)
    cli.add_argument("--publish",action="store_true")
    cli.add_argument("--private-receipt",action="store_true")
    a=cli.parse_args()
    require(a.lab is not None or not (a.publish or a.private_receipt),"Authorized inputs required to write")
    if a.lab:
        result,detail,dest=bundle(a.lab)
    else:
        result=read(PUBLIC)
    verdict=verify(result)
    if a.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    elif a.lab and PUBLIC.exists():
        require(result==read(PUBLIC),"Frozen public receipt")
    if a.private_receipt:
        target=dest/"签收.json"
        receipt=dict(detail,private=result["private"],aggregate_sha256=result["aggregate_sha256"])
        if target.exists():
            require(read(target)==receipt,"Private source decomposition remains unchanged")
        else:
            write_json(target,receipt)
    print("Validated #928",verdict)


if __name__=="__main__":
    main()

