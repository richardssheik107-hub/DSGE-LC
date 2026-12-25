"""#455. Frozen conditional stock responses against paired plant inventory surveys."""
import argparse
from pathlib import Path

import numpy as np

from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,mapped,months,
                     private_directory,read,require,rows,write_json)

DOC=ROOT/"references/lc_evidence_live_stock_target_20261225.json"
require(digest(DOC,True)=="271a9b91594cefd96c56d0082aedab8faff8b1b43303513b6257b505496e00a0",
        "Registered comparison changed")
P=read(DOC)
OUT=VERIFY/DOC.name
CERT={k:VERIFY/f"lc_evidence_{k}_20261225.json" for k in P["inputs_lf"]}
INDEX=ROOT/"references/lc_evidence_cross_outlook_20261220.json"
FILES=[DOC,INDEX,*CERT.values(),Path(__file__).resolve(),ROOT/"tests/test_lc_live_stock_target.py"]
LEVELS=months("2024-07","2025-09")
T=[m for m in LEVELS[1:] if m!="2025-04"]
PREV=dict(zip(LEVELS[1:],LEVELS))
SOURCES=P["sources"]
TARGETS=P["targets"]
EPS=P["threshold"]
LEDGERS=("links.csv","loss.csv","witness.csv")


def pin():
    for key,v in CERT.items():
        require(digest(v,True)==P["inputs_lf"][key],"Frozen input "+key)
    require(digest(INDEX,True)==P["old_index_lf"],"Frozen historical source")


def table(study,version,key,folder,file,area="实据校核_20261225"):
    return rows(study/area/(folder+version)/file, read(CERT[key])["local_sha256"][file])


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-10)


def verify452(ref,obs,pred):
    """Recreate the published #452 metrics from the same responses and original price errors."""
    # rows (qp, q, u, b, p, prior_basis, shift) and (quantity surprise, stock, basis)
    g,q,u,b,p,lag,shift=obs.T
    targets=np.column_stack((q,u,b))
    baseline=np.column_stack((g,np.zeros((len(g),2))))
    den=np.sum(targets**2,axis=0)
    require(np.all(den>0.) and np.sum(p*p)>0.,"Nonzero original metric scales")
    relative_price=np.sum((p-lag-shift)**2)/np.sum(p*p)
    for label,values in (("plain",baseline),("kernel",baseline+pred)):
        rel=np.sum((targets-values)**2,axis=0)/den
        key=ref[label]
        require(np.max(abs(np.sqrt(rel)-key["relative"]))<=.000050001 and
                abs(float(np.sqrt(rel.mean()))-key["joint3"])<=.000005001 and
                abs(float(np.sqrt((rel.sum()+relative_price)/4.))-key["joint4"])<=.000005001,
                "Reproduce stock, quantity, basis and fixed pre-announcement return")


def load(study,version):
    pin()
    replay=table(study,version,"live_prequote","公告前更新","replay.csv")
    cal=mapped([z for z in replay if z["quote"]=="close" and z["spot"]=="spot"],"month")
    dates=[m for m in months("2024-08","2026-06") if m!="2025-04"]
    require(list(cal)==dates and dates[:13]==T and
            all(z["same_ok"]==z["next_ok"]=="True" and z["d0"]<=z["b_day"]<z["forecast"][:10]<z["d"]
                for z in cal.values()),"Unchanged dual-leg validity and dated inputs")
    info=read(CERT["live_dated_children"])
    names=[z["name"] for z in info["cases"]]
    require(len(set(names))==len(names)==P["frozen"]["cases"],"All archived cases")
    given=table(study,version,"live_dated_children","消息更新","response.csv")
    keep=[x for x in given if all(x[k]==P["frozen"][k] for k in ("method","quote","leg"))]
    require(len(keep)==len(names)*len(cal),"No missing model output")
    obs=np.array([[float(x[k]) for k in ("plan","q","u","basis","p","prior_basis","same")]
                  for x in cal.values()])
    model=[]
    for ref in info["cases"]:
        seq=[x for x in keep if x["name"]==ref["name"]]
        require([x["month"] for x in seq]==dates and all(float(x["ess"])>0. for x in seq),
                "Same names, dates and nonempty probability weights")
        same([float(x["shift"]) for x in seq],obs[:,-1])
        estimates=np.array([[float(x[k]) for k in ("quantity","stock","basis")] for x in seq])
        for end,window in ((22,"early"),(13,"initial")):
            verify452(ref["panels"]["spot_close"]["same"]["windows"][window],obs[:end],estimates[:end])
        model.append(estimates[:13])
    readings=table(study,version,"live_inventory_clock","厂库月界","labels.csv")
    prior=mapped([r for r in readings if r["archive"]=="intake"],"month")
    post=[r for r in readings if r["archive"]=="post_registration"]
    require(list(prior)==LEVELS and len(post)==1 and post[0]["month"]==LEVELS[-1]
            and prior[LEVELS[-1]]["right"]=="" and float(post[0]["gap"])==14.,
            "Separate last ex-post bracket from the paired 12")
    anchors={**prior,LEVELS[-1]:post[0]}
    market=mapped(table(study,version,"emp_market","市场","monthly.csv","真实校准_20261225"),"month")
    issues=mapped(table(study,version,"live_plan","排产","issues.csv"),"target")
    for t in T:
        r=cal[t]
        p=PREV[t]
        require(r["forecast"]==issues[t]["forecast"] and r["d"]==market[t]["day"]
                and r["d0"]==market[p]["day"] and r["d"]<issues[t]["release"][:10],
                "Prior announcement and realized output separated")
        same([float(r["plan"]),float(r["q"]),float(r["u"]),float(r["basis"])],
             np.log([float(issues[t]["planned"])/float(issues[t]["prior"]),
                     float(market[t]["q"])/float(market[p]["q"]),
                     float(market[t]["mysteel"])/float(market[p]["mysteel"]),
                     float(market[t]["close"])/float(market[t]["spot"])]))
        same(float(issues[t]["prior"]),float(issues[p]["reported"]))
    vector=lambda k:np.array([float(anchors[t][k]) for t in LEVELS])
    M,L,R,F=[vector(k) for k in ("steel","last","right","fraction")]
    same(L,[float(market[t]["smm"]) for t in LEVELS])
    same(M,[float(market[t]["mysteel"]) for t in LEVELS])
    require(min(M.min(),L.min(),R.min())>0. and F.min()>=0. and F.max()<=1.,"Positive stock endpoints")
    stocks=np.log(np.stack((M,L,L+F*(R-L),R)))
    quantities=np.log(np.array([[float(issues[t]["reported"]),float(market[t]["q"]),
                                     float(market[t]["q"])+float(market[t]["recycle"])] for t in LEVELS]))
    idx=np.array([LEVELS.index(t) for t in T])
    q=(quantities[idx]-quantities[idx-1]).T
    same(q[1],obs[:13,1])
    same(stocks[0,idx]-stocks[0,idx-1],obs[:13,2])
    return names,obs[:13],np.stack(model),anchors,stocks,q


def windows(anchors):
    def dependencies(t):
        labels={t,PREV[t]}
        return labels|{anchors[m]["right_label"][:7] for m in labels}
    paired=np.array([i for i,t in enumerate(T) if dependencies(t)<=set(LEVELS)])
    short=np.array([i for i in paired if all(int(anchors[t]["gap"]) in (0,7) for t in (T[i],PREV[T[i]]))])
    require(paired.tolist()==list(range(12)) and len(short)==8,"Fixed observation windows")
    out={"paired":paired,"short":short,"extended":np.arange(13)}
    for t in LEVELS:
        retain=np.array([i for i in paired if t not in dependencies(T[i])])
        require(8<=len(retain)<len(paired),"Omit all links depending on this raw month")
        out["without_"+t]=retain
    return out


def signed(x):
    return np.where(abs(x)<=EPS,0,np.sign(x))


def mse_gain(actual,base,model):
    """Paired MSE reduction, positive for improvement."""
    a,b=actual-base,actual-model
    gain=((a*a)-(b*b)).mean(-1)
    same(gain,((model-base)*(2.*actual-base-model)).mean(-1))
    return gain


def extrema(last,other,idx,difference,gain):
    """Change in gain from each shared monthly log endpoint, before taking its extrema."""
    require(len(idx)==difference.shape[1] and len(idx)>0 and np.min(idx)>=1
            and np.max(idx)<len(last) and np.all(np.diff(idx)>0),"Adjacent date indices")
    c=np.zeros((len(difference),len(last)))
    d=2.*difference/len(idx)
    c[:,idx]+=d
    c[:,idx-1]-=d
    same(c.sum(1),np.zeros(len(c)))
    impact=c*(other-last)
    return gain+np.minimum(impact,0.).sum(1),gain+np.maximum(impact,0.).sum(1),impact


def endpoint_signs(steel,low,high):
    require(np.all(low<=high),"Observed direction bounds")
    return dict(opposite=int(np.sum(((steel>EPS)&(high< -EPS))|((steel< -EPS)&(low>EPS)))),
                same=int(np.sum(((steel>EPS)&(low>EPS))|((steel< -EPS)&(high< -EPS)))))


def comparison(stocks,idx,offset,base,model):
    # Arrays along the last dimension represent only the pre-specified paired links.
    m,l,c,r=stocks
    y=(stocks[:3,idx]-stocks[:3,idx-1])-offset
    gain=mse_gain(y[:,None,:],base,model)
    e=((y[:,None,:]-base)**2).mean(2)
    require(e.min()>0.,"Nonzero benchmark error")
    ratio=np.sqrt(((y[:,None,:]-model)**2).mean(2)/e)
    same_sign=(signed(model)[None,:,:]*signed(y)[:,None,:]>0).mean(2)
    lo,hi,impact=extrema(l,r,idx,model-base,gain[1])
    require(np.all(lo-EPS<=gain[2]) and np.all(gain[2]<=hi+EPS),"Prorated calendar is inside each band")
    for estimate,choose in ((lo,impact<0),(hi,impact>0)):
        picked=np.where(choose,r,l)
        actual=picked[:,idx]-picked[:,idx-1]-offset[1]
        same(mse_gain(actual,base,model),estimate)
    bottom,top=np.minimum(l,r),np.maximum(l,r)
    direction=endpoint_signs(y[0],bottom[idx]-top[idx-1]-offset[1],top[idx]-bottom[idx-1]-offset[1])
    for k,j in (("last",1),("calendar",2)):
        direction[k]=int(np.sum(signed(y[0])*signed(y[j])>0))
        direction[k+"_tie"]=int(np.sum(signed(y[0])*signed(y[j])==0))
    return dict(gain=gain,relative=ratio,hits=same_sign,lower=lo,upper=hi,impact=impact,direction=direction)


def evaluate(obs,pred,stocks,q,ix):
    idx=np.array([LEVELS.index(T[i]) for i in ix])
    g=obs[ix,0]
    h=pred[:,ix,0]+g
    u=pred[:,ix,1]
    zero=np.zeros_like(u)
    steel,primary,total=q[:,ix]
    matched=np.stack((steel,total,total))
    scores={}
    settings=dict(inventory=(matched*0.,zero,u),matched=(matched,-h,u-h),
                  primary=(np.tile(primary,(3,1)),-h,u-h),total=(np.tile(total,(3,1)),-h,u-h),
                  announcement=(matched,np.broadcast_to(-g,u.shape),u-h))
    for target,columns in settings.items():
        scores[target]=comparison(stocks,idx,*columns)
    a,b=scores["inventory"],scores["matched"]
    for k in ("matched","primary","total"):
        same(a["impact"],scores[k]["impact"])
    # In both targets adding U keeps forecast output fixed. One optimizer of the
    # endpoint choice serves both, even when the market output measure changes.
    same(a["gain"]-b["gain"],(2.*u*(matched[:,None,:]-h)).mean(2))
    same(b["gain"][1:]-a["gain"][1:],np.broadcast_to(b["gain"][1]-a["gain"][1],(2,len(u))))
    same(b["lower"]-a["lower"],b["upper"]-a["upper"])
    for k in ("quantity","basis"):
        y=obs[ix,1 if k=="quantity" else 3]
        plain=g if k=="quantity" else np.zeros(len(g))
        model=h if k=="quantity" else pred[:,ix,2]
        scores[k]=dict(gain=mse_gain(y,plain,model),
                       relative=np.linalg.norm(model-y,axis=1)/np.linalg.norm(plain-y))
    return scores

def both(scores,key):
    def get(item):
        return item[key] if key in ("lower","upper") else item["gain"][SOURCES.index(key)]
    return (get(scores["inventory"])>EPS)&(get(scores["matched"])>EPS)


def agreement(scores):
    pairs={label:both(scores,label) for label in [*SOURCES,"lower","upper"]}
    a=pairs["steel"]
    return {**pairs,**{"steel_"+k:a&v for k,v in pairs.items() if k!="steel"}}


def counts(x):
    return int(np.sum(x))


def categories(x):
    return "all" if np.all(x) else "some" if np.any(x) else "none"


def overall(runs):
    main=runs["paired"]
    drop=[v for k,v in runs.items() if k.startswith("without_")]
    report={}
    for key in TARGETS:
        v=main[key]
        gain=v["gain"]
        detail=dict(directions=v["direction"])
        for j,s in enumerate(SOURCES):
            losses=np.vstack([gain[j],*[d[key]["gain"][j] for d in drop]])
            detail[s]=dict(better=counts(gain[j]>EPS),worse=counts(gain[j]< -EPS),
                           robust=counts(np.all(losses>EPS,axis=0)),
                           median=round(float(np.median(v["relative"][j])),2),
                           median_hits=round(float(np.median(v["hits"][j])),2))
        detail.update(both_last=counts((gain[0]>EPS)&(gain[1]>EPS)),
                      both_calendar=counts((gain[0]>EPS)&(gain[2]>EPS)),
                      all_ends=counts(v["lower"]>EPS),possible=counts(v["upper"]>EPS),
                      adverse=counts(v["upper"]< -EPS))
        report[key]=detail
    verdict=agreement(main)
    omitted=[agreement(v) for v in drop]
    paired={k:counts(v) for k,v in verdict.items()}
    robust={k:counts(v & np.all([d[k] for d in omitted],axis=0)) for k,v in verdict.items()}
    no_common={k:sum(not np.any(d[k]) for d in omitted)
               for k in ("steel_last","steel_calendar","steel_upper")}
    others={name:{k:categories(v) for k,v in agreement(runs[name]).items()}
            for name in ("short","extended")}
    control={k:dict(better=counts(main[k]["gain"]>EPS),worse=counts(main[k]["gain"]< -EPS),
                    median=round(float(np.median(main[k]["relative"])),2))
             for k in ("quantity","basis")}
    return dict(paired=report,controls=control,combined=paired,stable=robust,
                no_common_after_removal=no_common,other=others)


def compute(study,version):
    names,obs,pred,anchors,stocks,q=load(study,version)
    groups=windows(anchors)
    runs={k:evaluate(obs,pred,stocks,q,ix) for k,ix in groups.items()}
    links,ledger,witness=[],[],[]
    for j,name in enumerate(names):
        for i,t in enumerate(T):
            p=PREV[t]
            ii=LEVELS.index(t)
            recorded=stocks[:3,ii]-stocks[:3,ii-1]
            links.append(dict(name=name,month=t,previous=p,plan=obs[i,0],production=obs[i,0]+pred[j,i,0],
                       U=pred[j,i,1],cover=pred[j,i,1]-obs[i,0]-pred[j,i,0],B=pred[j,i,2],
                       realized_basis=obs[i,3],shift=obs[i,6],q_steel=q[0,i],q_primary=q[1,i],q_total=q[2,i],
                       **dict(zip(SOURCES,recorded,strict=True))))
    for tag,metrics in runs.items():
        for j,name in enumerate(names):
            for key in TARGETS:
                v=metrics[key]
                out=dict(case=tag,name=name,target=key,n=len(groups[tag]),low=v["lower"][j],high=v["upper"][j],
                         gain_q=metrics["quantity"]["gain"][j],gain_basis=metrics["basis"]["gain"][j])
                for field in ("gain","relative","hits"):
                    out.update({field+"_"+label:v[field][i,j] for i,label in enumerate(SOURCES)})
                ledger.append(out)
                if key in ("inventory","announcement"):
                    witness.extend(dict(case=tag,name=name,target=key,month=t,impact=c,
                                        upper_pick=int(c>0.),lower_pick=int(c<0.))
                                   for t,c in zip(LEVELS,v["impact"][j],strict=True))
    tables=dict(zip(LEDGERS,(links,ledger,witness),strict=True))
    sizes={k:len(ix) for k,ix in groups.items() if not k.startswith("without_")}
    sizes.update(deletions=len(groups)-3,models=len(names))
    summary=dict(sha256_lf=fingerprints(FILES),samples=sizes,records={k:len(x) for k,x in tables.items()},
                 **overall(runs))
    return summary,tables


def validate(r):
    pin()
    check_hashes(r,FILES)
    require(set(r)=={"sha256_lf","local_sha256","samples","records","paired","combined","stable","other","controls",
                     "no_common_after_removal"}
            and r["samples"]==dict(models=14,paired=12,short=8,extended=13,deletions=15)
            and set(r["local_sha256"])==set(LEDGERS)
            and all(len(x)==64 and set(x)<=set("0123456789abcdef") for x in r["local_sha256"].values())
            and r["records"]==dict(zip(LEDGERS,(14*13,18*14*5,18*14*15*2),strict=True)),"Sample and privacy")
    def amount(x,max_n=14):
        return type(x) is int and 0<=x<=max_n
    def score(v):
        return type(v) is float and np.isfinite(v) and v>=0. and round(v,2)==v
    require(list(r["paired"])==TARGETS and set(r["controls"])=={"quantity","basis"},"Targets")
    for item in r["controls"].values():
        require(set(item)=={"better","worse","median"} and amount(item["better"]) and amount(item["worse"])
                and item["better"]+item["worse"]<=14 and score(item["median"]),"Fixed returns")
    for target,v in r["paired"].items():
        bands=["both_last","both_calendar","all_ends","possible","adverse"]
        require(set(v)=={"directions",*SOURCES,*bands} and all(amount(v[k]) for k in bands),
                "Only summary metrics")
        d=v["directions"]
        require(set(d)=={"same","opposite","last","calendar","last_tie","calendar_tie"}
                and all(amount(x,12) for x in d.values()),"Direction counts")
        for label in SOURCES:
            s=v[label]
            require(set(s)=={"better","worse","robust","median","median_hits"} and score(s["median"])
                    and score(s["median_hits"]) and s["median_hits"]<=1.
                    and all(amount(s[k]) for k in ("robust","better","worse"))
                    and s["robust"]<=s["better"]<=14-s["worse"],"Bounded summary")
            if label!="steel":
                require(v["all_ends"]<=s["better"]<=v["possible"]<=14-v["adverse"]
                        and v["both_"+label]<=min(s["better"],v["steel"]["better"])
                        and d["same"]<=d[label]<=12-d["opposite"]-d[label+"_tie"],"Nested events")
    require(r["paired"]["announcement"]["directions"]==r["paired"]["matched"]["directions"],
            "Target unchanged under the second benchmark")
    none=r["no_common_after_removal"]
    require(set(none)=={"steel_last","steel_calendar","steel_upper"} and
            all(amount(v,15) for v in none.values()) and
            none["steel_upper"]<=min(none["steel_last"],none["steel_calendar"]),
            "Leave-one-calendar-month results")
    labels={*SOURCES,"lower","upper","steel_last","steel_calendar","steel_lower","steel_upper"}
    for g in ("combined","stable"):
        v=r[g]
        require(set(v)==labels and all(amount(x) for x in v.values()),"Simultaneous comparison")
        for a in ("last","calendar"):
            require(v["lower"]<=v[a]<=v["upper"] and v["steel_lower"]<=v["steel_"+a]<=v["steel_upper"]
                    and v["steel_"+a]<=min(v[a],v["steel"]),"Common endpoint for both targets")
        for a in SOURCES:
            item="better" if g=="combined" else "robust"
            require(v[a]<=min(r["paired"][k][a][item] for k in ("inventory","matched")),"Same models")
    require(all(r["stable"][k]<=r["combined"][k] for k in labels) and set(r["other"])=={"short","extended"}
            and all(set(v)==labels and set(v.values())<={"all","some","none"} for v in r["other"].values()),
            "No adjacent-sample exact results")
    return r


def run(study,version,dest):
    require(not dest.resolve().is_relative_to(ROOT),"Keep survey measurements outside the repository")
    r,tables=compute(study,version)
    return validate(finish(private_directory(dest),r,tables))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--study",type=Path,required=True)
    cli.add_argument("--version",choices=("A","B"),required=True)
    cli.add_argument("--dest",type=Path,required=True)
    cli.add_argument("--public",action="store_true")
    args=cli.parse_args()
    result=run(args.study,args.version,args.dest)
    if args.public:
        write_json(OUT,result)
    elif OUT.exists():
        require(result==read(OUT),"Unexpected reproduction")
    print("Validated #455",args.version,result["records"])
