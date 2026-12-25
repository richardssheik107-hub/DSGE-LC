"""#448 Portable checks and separate raw XML, survey and calendar verification."""
import argparse
from calendar import monthrange
from copy import deepcopy
from datetime import date,timedelta
from itertools import combinations,product
from math import fsum
from pathlib import Path
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from scripts.lc_evidence import live_inventory_clock as m
from scripts.lc_evidence.record import close,digest,mapped,months,read,require,rows


def source_book(book):
    """Read only registered columns via the native Excel serial numbers and sheet XML."""
    require(digest(book)==m.P["book_sha256"], "Workbook changed")
    day0=date(1899,12,30)
    def xml(z,path):
        return ElementTree.fromstring(z.read(path))
    def parse(archive,key,columns):
        ws = xml(archive,"xl/workbook.xml").find("{*}sheets")
        target = next(s for s in ws if s.get("name")==key)
        rid = target.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        rel = xml(archive,"xl/_rels/workbook.xml.rels")
        path = next(x.get("Target") for x in rel if x.get("Id")==rid)
        path = path[1:] if path.startswith("/") else "xl/"+path
        for r in xml(archive,path).find("{*}sheetData"):
            v = {}
            for c in r:
                k = c.get("r").rstrip("0123456789")
                if k in columns and c.get("t","n")=="n" and c.findtext("{*}v"):
                    v[k]=float(c.findtext("{*}v"))
            yield v
    stock,production,monthly = {},{},{}
    with ZipFile(book) as z:
        for row in parse(z,"SMM碳酸锂周度产量库存&天数","ACRV"):
            for d,k,target in (("A","C",stock),("R","V",production)):
                if d in row and row[d]>40000:
                    stamp = day0+timedelta(days=int(row[d]))
                    if k=="V" and stamp>date(2025,9,30):
                        continue
                    require(stamp not in target and row[k]>0.,"Unique weekly measurement")
                    target[stamp]=row[k]
        for row in parse(z,"SMM月度新能源金属材料产量","BH"):
            if "B" in row and row["B"]>40000:
                t = (day0+timedelta(days=int(row["B"]))).isoformat()[:7]
                if t in m.ALL:
                    require(t not in monthly, "Duplicate month in raw sheet")
                    monthly[t]=row["H"]
    require(len(stock)==119 and len(production)==111 and len(monthly)==16,"Independent dates")
    return stock,production,monthly


def archive(study,version,book):
    stock,weekly,Qm=source_book(book)
    old=study/"生产决策_20261220/Mysteel/monthly.csv"
    steel=mapped(rows(old,read(m.INDEX)["private_sha256"][old.name]),"month")
    def checked(key,path):
        path=study/path
        receipt=read(m.CERTS["lc_evidence_"+key+"_20261225"])
        return mapped(rows(path,receipt["local_sha256"][path.name]),"month")
    steel.update(checked("forecast_extension","改期与市场_20261225/排产延续A/核验/monthly.csv"))
    plant=checked("survey_extension","改期与市场_20261225/调查扩展A/月度/articles.csv")
    routes=checked("emp_routes","真实校准_20261225/工艺"+version+"/routes.csv")
    q1={t:float(steel[t]["actual_t"]) for t in m.ALL}
    q2={t:sum(float(routes[t][k]) for k in ["mica_t","salt_t","sc_t"]) for t in m.ALL}
    q3={t:q2[t]+float(routes[t]["recycle_t"]) for t in m.ALL}
    q=dict(steel=q1,primary=q2,including_recycling=q3,worksheet=Qm)
    I={t:float(plant[t]["stock_mysteel"]) for t in m.LEVELS}
    return q,I,stock,weekly


def day(t):
    return date.fromisoformat(t+"-01")


def prev(t):
    return (day(t)-timedelta(days=1)).isoformat()[:7]


def month(d):
    return d.isoformat()[:7]


def end(t):
    d=day(t)
    return d.replace(day=monthrange(d.year,d.month)[1])


def labels(stock,weekly):
    original = {d for d in stock if d <= date(2025,9,30)}
    by = {t:sorted(d for d in original if month(d)==t) for t in m.ALL}
    left = {t:by[t][-1] for t in m.ALL}
    after = {t:min(d for d in stock if d>=end(t)) for t in m.LEVELS}
    valid,output = {},{}
    for t in m.LEVELS:
        a,b=left[prev(t)],left[t]
        count,remainder=divmod((b-a).days,7)
        expected=[a+timedelta(days=7*i) for i in range(1,count+1)]
        valid[t]=(not remainder and expected==by[t] and expected==sorted(d for d in weekly if a<d<=b))
        output[t]=fsum(weekly[d] for d in expected) if valid[t] else None
    def uses(t):
        return {t,prev(t),month(after[t]),month(after[prev(t)])}
    x=[t for t in months("2024-08","2025-09") if t!="2025-04"]
    p=[t for t in x if after[t] in original and after[prev(t)] in original]
    cut=[t for t in p if all((after[j]-left[j]).days in (0,7) for j in (t,prev(t)))]
    w=[t for t in x if valid[t] and valid[prev(t)]]
    cases=dict(original=x,paired=p,short=cut,weekly=w,lower_display=p,upper_display=p)
    for drop in m.LEVELS:
        cases["delete_"+drop]=[t for t in p if drop not in uses(t)]
    cases["additional"]=x
    return by,left,after,output,cases


def integral(q,left,t):
    k=left[prev(t)]+timedelta(days=1)
    rates=[]
    while k<=left[t]:
        rates.append(q[month(k)]/end(month(k)).day)
        k+=timedelta(days=1)
    return fsum(rates)


def scalar(g,d,x):
    # Pairwise centered covariance in unscaled sums.
    pairs=list(combinations(range(len(g)),2))
    return (fsum((g[i]-g[j])*(x[i]/d[i]-x[j]/d[j]) for i,j in pairs)/
            fsum((g[i]-g[j])**2 for i,j in pairs))


def expected(q,I,stock,by,left,after,links,box):
    p=[prev(t) for t in links]
    H=[I[t]-I[prev(t)] for t in links]
    L={t:stock[left[t]] for t in m.LEVELS}
    def inc(x):
        return [x[t]-x[prev(t)] for t in links]
    c=inc(L)
    a=[q[t] for t in p]
    b=[integral(q,left,t) for t in p]
    g=[(q[t]-q[prev(t)])/q[prev(t)] for t in links]
    h=[integral(q,left,t)/d-1 for d,t in zip(b,links)]
    gd=[(q[t]/end(t).day)/(q[prev(t)]/end(prev(t)).day)-1 for t in links]
    B=lambda x:scalar(g,a,x)
    week=[[stock[d]-stock[o] for d,o in zip(by[t],[left[prev(t)],*by[t][:-1]])] for t in links]
    vals=dict(steel=B(H),last=B(c),cross=B([r[0] for r in week]),middle=B([fsum(r[1:-1]) for r in week]),
              tail=B([r[-1] for r in week]),daily_steel=scalar(gd,a,H),daily_last=scalar(gd,a,c))
    target=scalar(h,b,c)
    vals.update(aligned=target,growth_effect=.5*((scalar(h,a,c)-B(c))+(target-scalar(g,b,c))),
                denominator_effect=.5*((scalar(g,b,c)-B(c))+(target-scalar(h,a,c))))
    effects={}
    if box:
        C={}
        for t in m.LEVELS:
            if t not in p and t not in links:
                effects[t]=0.
                continue
            r,l=after[t],left[t]
            C[t]=L[t] if l==r else (stock[l]*(r-end(t)).days+stock[r]*(end(t)-l).days)/(r-l).days
            jump=stock[r]-L[t]
            effects[t]=B([jump*((u==t)-(prev(u)==t)) for u in links])
        daily=B(inc(C))
        common=B(inc({k:stock[after[k]] for k in C}))
        nonzero=[e for e in effects.values() if e]
        # Enumerate every shared-endpoint vertex independently of the norm formula.
        corners=[vals["last"]+fsum(e for e,f in zip(nonzero,bits) if f)
                 for bits in product([0,1],repeat=len(nonzero))]
        vals.update(interpolated=daily,timing=B(c)-daily,remaining=daily-B(H),
                    common_low=min(B(c),common),common_high=max(B(c),common),
                    lower=min(corners),upper=max(corners))
    detail={}
    for j,t in enumerate(links):
        detail[t]=dict(q0=a[j],q1=q[t],integral0=b[j],integral1=integral(q,left,t),g=g[j],
                       daily=gd[j],g1=h[j],w=B([float(j==i) for i in range(len(g))]),
                       increment=c[j],stock_change=H[j])
    return vals,effects,detail


def verify_joint(ledger,points,case):
    fields=m.Q[:3]
    f=[];z=[];curves=[]
    for k in fields:
        curves.append([points[k][1][t] for t in m.LEVELS])
    for i,t in enumerate(m.LEVELS):
        item=ledger.pop((case,t))
        f.append(float(item["fraction"]))
        require(0.<=f[-1]<=1.,"Feasible shared inventory endpoint")
        dual=[float(item["dual_"+k]) for k in fields]
        v=float(item["value"])
        if not i:
            z=dual
            goal=v
        require(z==dual and v==goal,"One dual per joint problem")
        for j,k in enumerate(fields):
            close(curves[j][i],float(item["effect_"+k]))
    gap=[points[k][0]["last"]-points[k][0]["steel"] for k in fields]
    primal=max(abs(v+fsum(x*y for x,y in zip(f,s))) for v,s in zip(gap,curves))
    require(fsum(map(abs,z))<=1.+1.e-12,"Dual norm")
    lower=fsum(v*w for v,w in zip(gap,z))+fsum(min(0.,fsum(v*w for v,w in zip(col,z)))
                                                   for col in zip(*curves))
    close(primal,goal)
    close(lower,goal)
    return goal

def verify_fields(row,values):
    for k,v in values.items():
        if v is None:
            require(row[k] is None or row[k]=="","Unavailable field")
        elif isinstance(v,str):
            require(row[k]==v,"Calendar string")
        else:
            close(float(row[k]),v,tol=1.e-9)


def audit(study,version,book,receipt,tables):
    quantities,I,stock,weekly=archive(study,version,book)
    by,left,after,output,cases=labels(stock,weekly)
    def index(file,cols):
        tab=tables[file]
        result={tuple(r[k] for k in cols):r for r in tab}
        require(len(result)==len(tab)==receipt["records"][file],"Unique observations "+file)
        return result
    lab=index("labels.csv",["archive","month"])
    flows=index("flows.csv",["case","series","month"])
    moments=index("moments.csv",["case","series"])
    witness=index("witness.csv",["case","month"])
    for (archive_id,t),row in lab.items():
        a,b=left[prev(t)],left[t]
        c=None if after[t]>date(2025,9,30) and archive_id=="intake" else after[t]
        require(archive_id=="intake" or (archive_id=="post_registration" and t==m.LEVELS[-1]),"Clocks")
        gap=(c-b).days if c else None
        verify_fields(row,dict(previous_label=a.isoformat(),last_label=b.isoformat(),
                right_label=c.isoformat() if c else "",gap=gap,
                fraction=None if c is None else (0. if b==c else (end(t)-b).days/(c-b).days),
                n=len(by[t]),lag=(end(t)-b).days,steel=I[t],first=stock[by[t][0]],
                penultimate=stock[by[t][-2]],last=stock[b],right=stock[c] if c else None,
                complete=int(output[t] is not None),weekly_output=output[t]))
    distances={}
    stats={}
    for case,links in cases.items():
        box=case not in ("original","weekly")
        points={}
        for name,values in quantities.items():
            q=values.copy()
            if name=="steel" and case in ["lower_display","upper_display"]:
                q["2025-05"]+=(-5000. if case=="lower_display" else 5000.)
            outcome,shifts,details=expected(q,I,stock,by,left,after,links,box)
            for t,pair in details.items():
                verify_fields(flows.pop((case,name,t)),dict(previous=prev(t),**pair))
            report=moments.pop((case,name))
            verify_fields(report,dict(n=len(links),**outcome))
            if not box:
                verify_fields(report,{k:None for k in m.EDGE})
            if case=="weekly" and name=="worksheet":
                prior=[output[prev(t)] for t in links]
                actual=scalar([output[t]/y-1. for t,y in zip(links,prior)],prior,
                              [stock[left[t]]-stock[left[prev(t)]] for t in links])
            else:
                actual=None
            verify_fields(report,dict(weekly=actual))
            if case=="paired":
                published=receipt["paired"][name]
                require(all(abs(published[k]-v)<=.00500001 for k,v in outcome.items()),"Rounding")
            points[name]=(outcome,shifts)
        stats[case]={k:v[0] for k,v in points.items()}
        if box:
            distances[case]=verify_joint(witness,points,case)
    require(not flows and not moments and not witness,"Complete private checks")
    require(abs(distances["paired"]-receipt["joint_distance"])<=.00500001,"Published minimum")
    require(receipt["joint_match"]==(distances["paired"]<=1.e-8),"Joint equality")
    for case,prefix in [("short","short"),("additional","additional")]:
        require(receipt["diagnostics"][prefix+"_joint"]==(distances[case]<=1.e-8),"Supplement")
    def covers(z,x,k="lower",j="upper"):
        return z[k]-1.e-8<=x<=z[j]+1.e-8
    def category(values):
        options=set(values)
        if options=={True}:
            return "all"
        return "none" if options=={False} else "mixed"
    drops=[k for k in cases if k.startswith("delete_")]
    for name,v in receipt["paired"].items():
        x=stats["paired"][name]
        y=stats["short"][name]
        seq=[stats[k][name] for k in drops]
        require(v["zero"]==covers(x,0.) and v["attainable"]==covers(x,x["steel"]) and
                v["uniform"]==covers(x,x["steel"],"common_low","common_high") and
                v["short_reverse"]==(y["steel"]*y["last"]<0.) and v["short_target"]==covers(y,y["steel"])
                and v["short_zero"]==covers(y,0.),"Thresholds")
        require(v["delete_reversal"]==category(z["last"]*z["steel"]<0. for z in seq) and
                v["delete_zero"]==category(covers(z,0.) for z in seq) and
                v["delete_target"]==category(covers(z,z["steel"]) for z in seq),"Deletion flags")
    archives=["paired","lower_display","upper_display"]
    expected_checks={}
    for label,seq in (("original",stats["original"].values()),("short",stats["short"].values()),
                      ("additional",stats["additional"].values()),("broad",[stats[k]["steel"] for k in archives])):
        if label!="additional":
            expected_checks[label+"_reversal"]=category(z["last"]*z["steel"]<0. for z in seq)
        if label!="original":
            expected_checks[label+"_zero"]=category(covers(z,0.) for z in seq)
            expected_checks[label+"_target"]=category(covers(z,z["steel"]) for z in seq)
    w=stats["weekly"]["worksheet"]
    prod=scalar([output[t]/output[prev(t)]-1. for t in cases["weekly"]],
                [output[prev(t)] for t in cases["weekly"]],
                [stock[left[t]]-stock[left[prev(t)]] for t in cases["weekly"]])
    expected_checks.update(
        additional_sign=category(z["interpolated"]*z["last"]>0 for z in stats["additional"].values()),
        additional_joint=distances["additional"]<=1.e-8,short_joint=distances["short"]<=1.e-8,
        broad_joint=category(distances[k]<=1.e-8 for k in archives),
        delete_joint=category(distances[k]<=1.e-8 for k in drops),
        weekly_same_sign=w["last"]*prod>0.,integral_same_sign=w["aligned"]*prod>0.)
    require(receipt["diagnostics"]==expected_checks,"Review all released categorical claims")
    return len(cases),len(distances)


def local(study,version,dest,book):
    receipt=m.validate(read(dest/"audit.json"))
    require(receipt==read(m.OUT),"Unexpected public comparison")
    tables={k:rows(dest/k,h) for k,h in receipt["local_sha256"].items()}
    print(version,"Independent cases and joint certificates",audit(study,version,book,receipt,tables))


class TestInventoryClock(unittest.TestCase):
    def test_single_endpoint(self):
        # Two linked changes with the same weight cancel an uncertain common middle level.
        v=m.endpoints(np.array([.5,.5]),[0,1],[1,2],3)
        a=np.array([20.,21.,25.])
        b=np.array([20.,41.,25.])
        bounds=m.edge_range(v,a,b)
        for bound in bounds.values():
            self.assertAlmostEqual(bound,2.5)
        # The omitted middle link has zero weight. There is no spliced difference.
        w=m.endpoints(np.array([.3,-.6]),[0,2],[1,3],4)
        np.testing.assert_allclose(w,[-.3,.3,.6,-.6])
        with self.assertRaises(ValueError):
            m.coefficients(np.zeros(4),np.ones(4))

    def test_joint_box(self):
        # Individually attainable points require incompatible endpoint choices.
        y=np.array([0.,-1.])
        D=np.ones((2,1))
        err,f,z=m.joint(y,D)
        self.assertAlmostEqual(err,.5)
        self.assertAlmostEqual(f[0],.5)
        self.assertAlmostEqual(y@z+sum(np.minimum(z@D,0.)),.5)
        self.assertAlmostEqual(m.joint(y,np.eye(2))[0],0.)

    def test_calendar_days(self):
        q={"2025-02":28.,"2025-03":62.}
        labs={"2025-02":date(2025,2,26),"2025-03":date(2025,3,30)}
        self.assertEqual(m.integrate(q,labs,"2025-03"),62.)
        self.assertEqual(integral(q,labs,"2025-03"),62.)
        data={"2025-02":{"right_label":"2025-03-04"},"2025-03":{"right_label":"2025-04-04"}}
        self.assertEqual(m.dependencies(data,"2025-03"),{"2025-02","2025-03","2025-04"})

    def test_release_reconciliation(self):
        old=read(m.CERTS[m.P["release_projection"]["key"]])
        m.receipt_check(old)
        old["calendar"]["n"]+=1
        with self.assertRaises(ValueError):
            m.receipt_check(old)

    def test_public(self):
        s=m.validate(read(m.OUT))
        for key in ["additional_joint","additional_sign","additional_zero","additional_target"]:
            self.assertNotIsInstance(s["diagnostics"][key],float)
        damaged=deepcopy(s)
        damaged["paired"]["steel"]["last"]+=.1
        with self.assertRaises(ValueError):
            m.validate(damaged)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--book",type=Path,required=True)
    parser.add_argument("--version",choices=("A","B"),required=True)
    parser.add_argument("--dest",type=Path,required=True)
    args=parser.parse_args()
    local(args.study,args.version,args.dest,args.book)
