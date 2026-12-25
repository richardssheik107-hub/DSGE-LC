"""#455. Independent raw workbook/announcement review and a two-state endpoint recursion."""
import argparse
from calendar import monthrange
from copy import deepcopy
from datetime import datetime
from math import fsum,log,sqrt
from pathlib import Path
from statistics import median
import unittest

import numpy as np

from scripts.lc_evidence import live_stock_target as m
from scripts.lc_evidence.record import close,digest,mapped,read,require,rows


def inventory(book):
    import openpyxl
    require(digest(book)==m.P["book_sha256"],"SMM archive changed")
    wb=openpyxl.load_workbook(book,read_only=True,data_only=True)
    try:
        weekly=wb["SMM碳酸锂周度产量库存&天数"]
        monthly=wb["SMM月度新能源金属材料产量"]
        pairs=[(a.date(),float(z)) for a,_,z in weekly.iter_rows(min_row=3,max_col=3,values_only=True)
               if isinstance(a,datetime)]
        totals=[(v[1].strftime("%Y-%m"),float(v[7])) for v in monthly.iter_rows(min_row=5,max_col=8,values_only=True)
                if isinstance(v[1],datetime) and v[1].strftime("%Y-%m") in m.LEVELS]
    finally:
        wb.close()
    require(len(pairs)==len(dict(pairs))==119 and len(totals)==len(dict(totals))==15,"Original row counts")
    return dict(pairs),dict(totals)


def sources(study,version,book):
    def get(key,path):
        p=study/path
        return rows(p,read(m.CERT[key])["local_sha256"][p.name])
    live="实据校核_20261225/"
    ap="改期与市场_20261225/"
    hp="真实校准_20261225/"
    steel=mapped(get("survey_extension",ap+"调查扩展A/月度/articles.csv"),"month")
    inputs=study/"生产决策_20261220/Mysteel/monthly.csv"
    notices=mapped(rows(inputs,read(m.INDEX)["private_sha256"][inputs.name]),"month")
    notices.update(mapped(get("forecast_extension",ap+"排产延续A/核验/monthly.csv"),"month"))
    routes=mapped(get("emp_routes",hp+"工艺"+version+"/routes.csv"),"month")
    market=mapped(get("emp_market",hp+"市场"+version+"/monthly.csv"),"month")
    bar=get("live_prequote",live+"公告前更新"+version+"/bars.csv")
    bars={(r["month"],r["mark"]):r for r in bar
          if r["quote"]=="close" and r["leg"]=="same" and r["mark"] in ("d0","b")}
    responses=get("live_dated_children",live+"消息更新"+version+"/response.csv")
    frozen={(r["name"],r["month"]):r for r in responses
            if (r["quote"],r["leg"],r["method"])==("spot_close","same","kernel")}
    require(len(frozen)==14*22,"Conditional forecasts")
    weekly,wq=inventory(book)
    observations={}
    for t in m.LEVELS:
        d=datetime.strptime(t,"%Y-%m").date()
        last=d.replace(day=monthrange(d.year,d.month)[1])
        a=max(x for x in weekly if x<=last)
        b=min(x for x in weekly if x>=last)
        proxy=weekly[a] if a==b else (weekly[a]*(b-last).days+weekly[b]*(last-a).days)/(b-a).days
        s=routes[t]
        q=sum(float(s[k]) for k in ("sc_t","salt_t","mica_t"))
        close(wq[t],q+float(s["recycle_t"]))
        require(a.strftime("%Y-%m")==t and steel[t]["published"][:7]>t,"Stock observation clock")
        observations[t]=dict(steel=float(steel[t]["stock_mysteel"]),last=weekly[a],calendar=proxy,right=weekly[b],
            q_total=wq[t],q_primary=q,q_steel=float(notices[t]["actual_t"]),
            posterior=b.strftime("%Y-%m"),days=(b-a).days)
    considered={}
    for p,t in zip(m.LEVELS,m.LEVELS[1:]):
        issue=notices[t]
        date=issue["plan_reported"][:10]
        if market[t]["day"]==date:
            require(t=="2025-04","Same-day exclusion")
            continue
        f,b=bars[t,"d0"],bars[t,"b"]
        require(f["code"]==b["code"] and f["day"]==market[p]["day"]<=b["day"]<date
                <market[t]["day"]<issue["reported"][:10],"Same contract and earlier clock")
        prior=float(issue["prior_t"])
        close(prior,observations[p]["q_steel"])
        g=log(float(issue["planned_t"])/prior)
        shift=log(float(b["price"])/float(f["price"]))
        realized=log(float(market[t]["close"])/float(market[t]["spot"]))
        row=dict(plan=g,shift=shift,realized_basis=realized)
        for k in ("q_total","q_steel","q_primary","steel","last","calendar"):
            row[k]=log(observations[t][k]/observations[p][k])
        considered[t]=row
    require(list(considered)==m.T,"Unchanged dates")
    def touch(t):
        p=m.PREV[t]
        return {p,t,observations[p]["posterior"],observations[t]["posterior"]}
    paired=[t for t in considered if max(touch(t))<=m.LEVELS[-1]]
    groups=dict(paired=paired,extended=list(considered),
                short=[t for t in paired if max(observations[j]["days"] for j in (t,m.PREV[t]))<=7])
    groups.update({"without_"+k:[t for t in paired if k not in touch(t)] for k in m.LEVELS})
    return observations,considered,groups,frozen


def recursion(steps,ledger):
    """Exact min/max via a path through two alternatives per original monthly endpoint."""
    lo,hi=[0.,0.],[0.,0.]
    for j in range(1,len(steps)):
        old,new=steps[j-1],steps[j]
        move=ledger.get(j)
        def gain(a,b):
            if move is None:
                return 0.
            sub,base,model=move
            y=log(new[b]/old[a])-sub
            return (y-base)**2-(y-model)**2
        lo=[min(lo[a]+gain(a,b) for a in range(2)) for b in range(2)]
        hi=[max(hi[a]+gain(a,b) for a in range(2)) for b in range(2)]
    return min(lo)/len(ledger),max(hi)/len(ledger)


def qkey(target,source):
    if target=="inventory":
        return None
    if target in ("matched","announcement"):
        return "q_steel" if source=="steel" else "q_total"
    return "q_"+target


def point(c,r,target,source):
    key=qkey(target,source)
    offset=c[key] if key else 0.
    drift=c["plan"]+float(r["quantity"])
    model=float(r["stock"])-(drift if key else 0.)
    base=-c["plan"] if target=="announcement" else (-drift if key else 0.)
    return c[source]-offset,base,model,offset


def ratio(points):
    a=fsum((y-b)**2 for y,b,_ in points)
    c=fsum((y-p)**2 for y,_,p in points)
    return (a-c)/len(points),sqrt(c/a)


def direction(x):
    return (1 if x>1.e-12 else -1 if x< -1.e-12 else 0)


def assess_case(steps,observed,pred,dates,target):
    check={}
    ledger={}
    for s in ("steel","last","calendar"):
        trial=[]
        for t in dates:
            y,b,p,d=point(observed[t],pred[t],target,s)
            trial.append((y,b,p))
            if s=="last":
                ledger[m.LEVELS.index(t)]=(d,b,p)
        check["gain_"+s],check["relative_"+s]=ratio(trial)
        check["hits_"+s]=sum(direction(y)*direction(p)==1 for y,b,p in trial)/len(trial)
    check["low"],check["high"]=recursion(steps,ledger)
    check["gain_q"],_=ratio([(observed[t]["q_primary"],observed[t]["plan"],
                              observed[t]["plan"]+float(pred[t]["quantity"])) for t in dates])
    check["gain_basis"],_=ratio([(observed[t]["realized_basis"],0.,float(pred[t]["basis"])) for t in dates])
    return check,ledger


def verify_choice(witness,case,name,target,ledger,steps,scores):
    values=[]
    for j,t in enumerate(m.LEVELS):
        x=witness.pop((case,name,target,t))
        alt=[]
        for k,(sub,base,model) in ledger.items():
            def gain(p,q):
                y=log(q/p)-sub
                return (y-base)**2-(y-model)**2
            left=steps[k-1][0]
            right=steps[k][0]
            alt.append(gain(steps[k-1][int(k-1==j)],steps[k][int(k==j)])-gain(left,right))
        close(fsum(alt)/len(alt),float(x["impact"]),tol=1.e-11)
        values.append(x)
    for bound,key in (("low","lower_pick"),("high","upper_pick")):
        picks=[v[int(z[key])] for v,z in zip(steps,values)]
        trial=[(log(picks[k]/picks[k-1])-sub,base,model) for k,(sub,base,model) in ledger.items()]
        close(ratio(trial)[0],scores[bound],tol=1.e-10)


def summary_check(receipt,groups,observations,observed,stats,names,controls):
    pos=lambda x:x>1.e-12
    def ok(t,k,field,name):
        return pos(stats[t,name,k][field])
    def sign_class(x):
        return "all" if all(x) else "some" if any(x) else "none"
    def joint(case,name,series):
        if series.startswith("steel_"):
            return joint(case,name,"steel") and joint(case,name,series[6:])
        field={"lower":"low","upper":"high"}.get(series,"gain_"+series)
        return all(ok(case,k,field,name) for k in ("inventory","matched"))
    drops=[k for k in groups if k.startswith("without_")]
    checks=["paired",*drops]
    for s,count in receipt["combined"].items():
        require(count==sum(joint("paired",n,s) for n in names),"Joint criterion")
        require(receipt["stable"][s]==sum(all(joint(case,n,s) for case in checks) for n in names),
                "Deletion robustness")
        if s in receipt["no_common_after_removal"]:
            require(receipt["no_common_after_removal"][s]==sum(
                not any(joint(case,n,s) for n in names) for case in drops),"No common case after omissions")
        for case in ("short","extended"):
            require(receipt["other"][case][s]==sign_class([joint(case,n,s) for n in names]),
                    "No exact secondary sample result")
    def distribution(gains,relative):
        return dict(better=sum(pos(x) for x in gains),worse=sum(pos(-x) for x in gains),
                    median=round(median(relative),2))
    for k,entry in receipt["controls"].items():
        require(entry==distribution(*zip(*controls[k])),"Quantity and basis benchmarks")
    for k,v in receipt["paired"].items():
        pts=[stats["paired",n,k] for n in names]
        for s in m.SOURCES:
            out=distribution([x["gain_"+s] for x in pts],[x["relative_"+s] for x in pts])
            out["robust"]=sum(all(ok(case,k,"gain_"+s,n) for case in checks) for n in names)
            out["median_hits"]=round(median(x["hits_"+s] for x in pts),2)
            require(v[s]==out,"Single target scores")
            if s!="steel":
                require(v["both_"+s]==sum(pos(x["gain_steel"]) and pos(x["gain_"+s]) for x in pts),
                        "Paired gains")
        require(v["all_ends"]==sum(pos(x["low"]) for x in pts)
                and v["possible"]==sum(pos(x["high"]) for x in pts)
                and v["adverse"]==sum(pos(-x["high"]) for x in pts),"All shared endpoints")
        dirs={key:0 for key in ("same","opposite","last","last_tie","calendar","calendar_tie")}
        for t in groups["paired"]:
            p=m.PREV[t]
            offset=lambda s:observed[t][qkey(k,s)] if qkey(k,s) else 0.
            m_sign=direction(observed[t]["steel"]-offset("steel"))
            for s in ("last","calendar"):
                x=m_sign*direction(observed[t][s]-offset(s))
                dirs[s]+=int(x==1)
                dirs[s+"_tie"]+=int(x==0)
            signs=[m_sign*direction(log(observations[t][y]/observations[p][x])-offset("last"))
                   for x in ("last","right") for y in ("last","right")]
            dirs["same"]+=int(min(signs)==1)
            dirs["opposite"]+=int(max(signs)==-1)
        require(dirs==v["directions"],"Survey directions")

def verify(study,version,book,receipt,tables):
    archive,obs,groups,frozen=sources(study,version,book)
    names=sorted(set(k[0] for k in frozen))
    def unique(file,keys):
        ledger=tables[file]
        result={tuple(x[k] for k in keys):x for x in ledger}
        require(len(result)==len(ledger)==receipt["records"][file],"Ledger size")
        return result
    links=unique("links.csv",["name","month"])
    losses=unique("loss.csv",["case","name","target"])
    witness=unique("witness.csv",["case","name","target","month"])
    steps=[(archive[t]["last"],archive[t]["right"]) for t in m.LEVELS]
    stats={}
    controls=dict(quantity=[],basis=[])
    for name in names:
        pred={t:frozen[name,t] for t in obs}
        for t,y in obs.items():
            r=pred[t]
            z=links.pop((name,t))
            q=y["plan"]+float(r["quantity"])
            u=float(r["stock"])
            require(z["previous"]==m.PREV[t],"No gaps joined")
            for k,val in dict(**y,production=q,U=u,B=float(r["basis"]),cover=u-q).items():
                close(float(z[k]),val,tol=1.e-11)
            close(y["shift"],float(r["shift"]),tol=1.e-11)
        sample=groups["paired"]
        controls["quantity"].append(ratio([(obs[t]["q_primary"],obs[t]["plan"],
                                        obs[t]["plan"]+float(pred[t]["quantity"])) for t in sample]))
        controls["basis"].append(ratio([(obs[t]["realized_basis"],0.,float(pred[t]["basis"])) for t in sample]))
        for case,dates in groups.items():
            for target in m.TARGETS:
                scores,ledger=assess_case(steps,obs,pred,dates,target)
                row=losses.pop((case,name,target))
                require(int(row["n"])==len(dates),"Complete paired case")
                for k,v in scores.items():
                    close(v,float(row[k]),tol=1.e-10)
                stats[case,name,target]=scores
                if target in ("inventory","announcement"):
                    verify_choice(witness,case,name,target,ledger,steps,scores)
    require(not losses and not witness and not links,"Every record checked")
    summary_check(receipt,groups,archive,obs,stats,names,controls)
    return len(stats)


def local(study,version,book,dest):
    receipt=m.validate(read(dest/"audit.json"))
    require(receipt==read(m.OUT),"Published summary")
    tables={k:rows(dest/k,h) for k,h in receipt["local_sha256"].items()}
    print(version,"Raw workbook, bulletin, fixed returns and endpoint recursions",verify(study,version,book,receipt,tables))


class TestStockTarget(unittest.TestCase):
    def test_shared_endpoint(self):
        # Adjacent links have equally sized forecast adjustments. Their shared level cancels.
        steps=[(2.,2.),(3.,19.),(5.,5.)]
        ledger={1:(0.,0.,.3),2:(0.,0.,.3)}
        lo,hi=recursion(steps,ledger)
        self.assertAlmostEqual(lo,hi)
        l=np.log([x[0] for x in steps])
        r=np.log([x[1] for x in steps])
        a,b,w=m.extrema(l,r,np.array([1,2]),np.array([[.3,.3]]),np.array([lo]))
        self.assertAlmostEqual(w[0,1],0.)
        self.assertAlmostEqual(float(a[0]),lo)
        self.assertAlmostEqual(float(b[0]),hi)
        # With a zero-weight missing transition, no splice joins the calendar gap.
        l=np.log([10.,9.,14.,12.])
        r=np.log([7.,11.,18.,19.])
        q=np.array([[.1,-.2]])
        y=np.array([l[1]-l[0],l[3]-l[2]])
        observed=m.mse_gain(y,q*0.,q)
        a,b,w=m.extrema(l,r,np.array([1,3]),q,observed)
        rows=list(zip(np.exp(l),np.exp(r)))
        bounds=recursion(rows,{1:(0.,0.,.1),3:(0.,0.,-.2)})
        np.testing.assert_allclose([a[0],b[0]],bounds)
        with self.assertRaises(ValueError):
            m.extrema(l,r,np.array([1,1]),q,observed)

    def test_cover_projection(self):
        # Coverage changes use log growth, and both sides hold the output forecast fixed.
        actual=np.array([.03,.02,-.1])
        growth=np.array([.01,.03,.02])
        U=np.array([[.01,-.02,-.03]])
        H=np.array([[.04,.01,-.02]])
        first=m.mse_gain(actual,0.,U)
        second=m.mse_gain(actual-growth,-H,U-H)
        np.testing.assert_allclose(first-second,2.*np.mean(U*(growth-H),axis=1))
        self.assertNotAlmostEqual(float(first[0]),float(second[0]))

    def test_robust_sign(self):
        out=m.endpoint_signs(np.array([1.,-1.,1.,-1.,0.]),np.array([1.,1.,-1.,-2.,-1.]),
                             np.array([2.,2.,2.,0.,-.5]))
        self.assertEqual(out,dict(same=1,opposite=1))

    def test_public(self):
        r=m.validate(read(m.OUT))
        d=deepcopy(r)
        d["combined"]["steel_upper"]=15
        with self.assertRaises(ValueError):
            m.validate(d)
        d=deepcopy(r)
        d["other"]["extended"]["steel"]=1
        with self.assertRaises(ValueError):
            m.validate(d)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--study",type=Path,required=True)
    cli.add_argument("--book",type=Path,required=True)
    cli.add_argument("--version",choices=("A","B"),required=True)
    cli.add_argument("--dest",type=Path,required=True)
    args=cli.parse_args()
    local(args.study,args.version,args.book,args.dest)
