"""#917. Accounting restrictions for strict monthly salt use and cathode completion."""
import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog

from . import dispatch_hours_demand as d
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/"references/lc_evidence_dispatch_recipe_intensity_20261230.json"
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*d.FILES,d.PUBLIC,REG,Path(__file__).resolve(),
                           ROOT/"docs/917_lc_dispatch_recipe_intensity.md",
                           ROOT/"tests/test_lc_dispatch_recipe_intensity.py"]))
LIMIT = .01
EPS = 1e-8
TYPES = ("LN","five","wide")
MODES = ("zero","per_day","per_month","other_nonnegative")


def nxt(m):
    year, mo = map(int,m.split("-"))
    return f"{year + int(mo==12)}-{mo%12+1:02}"


def inspect_sources(lab):
    spec=d.plan()
    d.verify(read(d.PUBLIC))
    sealed, files = d.sealed(lab, spec)
    result=[]
    for ed in "AB":
        cal,use,_,clock = d.clocks(files,ed)
        tables,verify = d.materials(files,sealed,spec,cal,use)
        cohort=[m for m in d.months(*d.PERIODS["late"]) if use[m]["quality"]=="strict"]
        next_cuts=[cal[nxt(m)]["day"] for m in cohort]
        product_early=sum(d.earlier(tables["F302"][m]["edition"],q)
                          for m,q in zip(cohort,next_cuts,strict=True))
        result.append((tables,use,verify,clock,product_early))
    require(result[0]==result[1], "A/B both re-read actual survey numbers and dates")
    return result[0], {n:digest(p) for n,p in sealed.items()
                                    if n in ("use_clock.csv","source_columns.csv","audit.json")}


def products(table,month,basket,radius):
    keys=list(d.PRODUCTS[basket].values())
    row=table[month]
    amounts=np.array([sum(row[k] for k in ks) for ks in keys],dtype=float)
    half=radius*np.array([len(ks) for ks in keys])
    require((amounts>=half).all(),"Product levels outside the structural zero")
    return amounts-half,amounts+half


def family(table,use,dates,basket,mode,lag,radius,free):
    keys=d.PRODUCTS[basket]
    rates=d.intervals()
    n=len(keys)
    edges=(0,1) if lag else (0,)
    bkg = mode in ("per_day","per_month")
    lbs=np.array([rates[k][0] for k in keys])
    ubs=np.array([rates[k][1] for k in keys])
    scale=np.mean([int(use[m]["value"]) for m in dates])
    # All decision variables and row residuals use order-one coordinates.
    k=len(edges)*n+int(bkg)+1
    A=[]; B=[]; tags=[]
    for m in dates:
        y=float(use[m]["value"])
        parts=[products(table,m if not h else nxt(m),basket,radius) for h in edges]
        low=np.concatenate([x[0] for x in parts])
        high=np.concatenate([x[1] for x in parts])
        if bkg:
            term=scale*(d.duration(m)/30. if mode=="per_day" else 1.)
            low=np.r_[low,term]
            high=np.r_[high,term]
        A.append(np.r_[low/y,-1.])
        B.append(1.+radius/y)
        tags.append(m)
        if mode!="other_nonnegative":
            A.append(np.r_[-high/y,-1.])
            B.append(-1.+radius/y)
            tags.append(m)
    if not free:
        for j in range(n):
            x=np.zeros(k)
            for h in range(len(edges)):
                x[h*n+j]=1.
            A.extend([x, -x])
            B.extend([ubs[j],-lbs[j]])
            tags.extend(["range","range"])
    return np.asarray(A),np.asarray(B),np.asarray(tags),scale


def solve(A,b,method):
    cost=np.eye(A.shape[1])[-1]
    with catch_warnings():
        filterwarnings("ignore",message="Unrecognized options detected")
        q=linprog(cost,A_ub=A,b_ub=b,bounds=(0,None),method=method,
                  options={"threads":1,"primal_feasibility_tolerance":1e-10,
                           "dual_feasibility_tolerance":1e-10,"ipm_optimality_tolerance":1e-10})
    require(q.success,"Feasible soft target and optimum required")
    w=q.x
    y=-q.ineqlin.marginals
    lower=-b@y
    residuals = [max(0.,(A@w-b).max()), max(0.,-w.min()), max(0.,-y.min()),
                 max(0.,-(A.T@y+cost).min()), abs(lower-cost@w)]
    require(max(residuals)<EPS,"Primal, nonnegative multiplier, dual and objective gap")
    return float(cost@w),w,y,max(residuals)


def short_witness(A,b,tag,dates):
    # An irreducible subset at the stated gate; for short main series check all
    # one-/two-month subsets first so a reported pair is sufficient by itself.
    strict = tuple(dates)
    def gap(group):
        keep=np.isin(tag,(*group,"range"))
        return solve(A[keep],b[keep],"highs-ds")[0]
    for n in (1,2):
        for months in itertools.combinations(strict,n):
            if gap(months)>LIMIT+EPS:
                return months
    group=list(strict)
    for m in strict:
        rest=tuple(x for x in group if x!=m)
        if gap(rest)>LIMIT+EPS:
            group=list(rest)
    require(len(group)>1 and all(gap(tuple(x for x in group if x!=m))<=LIMIT+EPS for m in group),
            "Minimal under removal of any included month")
    return tuple(group)


def check(table,use,dates,basket,mode,lag,radius,free,proof):
    A,b,tags,scale=family(table,use,dates,basket,mode,lag,radius,free)
    optimum,w,y,err=solve(A,b,"highs-ds")
    other,_,_,err2=solve(A,b,"highs-ipm")
    require(abs(optimum-other)<EPS,"Independent HiGHS simplex/IPM objective")
    if not free and mode=="other_nonnegative" and not lag:
        products_low=np.asarray([products(table,m,basket,radius)[0] for m in dates])
        low=np.array([d.intervals()[k][0] for k in d.PRODUCTS[basket]])
        reported=np.array([int(use[m]["value"]) for m in dates])
        hand=np.maximum(0.,(products_low@low-reported-radius)/reported).max()
        require(abs(optimum-hand)<EPS,"Independent one-sided lower-bound check")
    witness=short_witness(A,b,tags,dates) if proof and optimum>LIMIT+EPS else ()
    return dict(n=len(dates), first=dates[0],last=dates[-1],percent=100*optimum,
                fits_onepct=optimum<=LIMIT+EPS,fits_print=optimum<=EPS,proof=list(witness),
                max_cert_error=max(err,err2,abs(optimum-other)),scale=scale,
                witness_coefficients=w.tolist(),multipliers=y.tolist())


def arc(table,use,basket,m,n,daily,radius):
    lo1,hi1=products(table,m,basket,radius)
    lo2,hi2=products(table,n,basket,radius)
    rates=d.intervals()
    box=[rates[k] for k in d.PRODUCTS[basket]]
    adjustment=d.duration(m)/d.duration(n) if daily else 1.
    ext=[]
    for z in itertools.product(*box):
        ext.append((adjustment*(lo2@z)/(hi1@z),adjustment*(hi2@z)/(lo1@z)))
    model=np.log([min(x[0] for x in ext),max(x[1] for x in ext)])
    u,v=[int(use[x]["value"]) for x in (m,n)]
    observed=np.log([adjustment*(v-radius)/(u+radius),adjustment*(v+radius)/(u-radius)])
    intersects=bool(max(model[0],observed[0])<=min(model[1],observed[1]))
    # Small or near-flat growth gives an unstable arc elasticity interval.
    bounded=model[0]>.01 or model[1]<-.01
    ratios=[x/y for x in observed for y in model] if bounded else []
    return dict(unit_possible=intersects, predicted=model.tolist(), observed=observed.tolist(),
                elasticities=[float(min(ratios)),float(max(ratios))] if bounded else None)


def cohorts(tables,use):
    early=[m for m in d.months(*d.PERIODS["early"]) if use[m]["quality"]=="strict"]
    late=[m for m in d.months(*d.PERIODS["late"]) if use[m]["quality"]=="strict"]
    require(len(early)==4 and len(late)==10 and all(nxt(m)==n for m,n in zip(late,late[1:])), "Frozen clock")
    return early,late


def compute(tables,use):
    early,late=cohorts(tables,use)
    result={}
    configurations=[]
    for b in TYPES:
        for mode in MODES:
            for free in (False,True) if mode in ("zero","per_day") else (False,):
                configurations.append(("F302","late",late,b,mode,free))
    for tag,subset in (("first5",late[:5]),("second5",late[5:])):
        for mode in ("zero","per_day","per_month"):
            configurations.append(("F302",tag,subset,"LN",mode,False))
    for source,months in (("20250426",early),("20250920",early),("20260223",late),("F309",late),("SMM",early)):
        term=[m for m in months if m in tables[source]]
        for mode in ("zero","per_day"):
            configurations.append((source,"early" if months==early else "late",term,"LN",mode,False))
    common=[m for m in late if m in tables["CITIC"] and m in tables["F302"]]
    for source in ("F302","CITIC"):
        for mode in ("zero","per_day","other_nonnegative"):
            configurations.append((source,"common",common,"wide",mode,False))
    for source,tag,period,basket,mode,free in configurations:
        for lag in (False,True):
            joint=[m for m in period if m in tables[source] and nxt(m) in tables[source]]
            if not lag and len(joint)<len(period) and joint:
                periods=[("all",period),("lead_overlap",joint)]
            else:
                periods=[("lead_overlap",joint)] if lag else [("all",period)]
            for overlap,months in periods:
                if not months:
                    continue
                for radius in (0.,.5,2.):
                    key="/".join((source,tag,basket,mode,"free" if free else "firm",
                                  "lead" if lag else "same",overlap,str(radius)))
                    proof=radius==.5 and source=="F302" and tag=="late" and basket=="LN"
                    result[key]=check(tables[source],use,months,basket,mode,lag,radius,free,proof)
    for k,r in result.items():
        if k.endswith("/0.0"):
            other=result[k.removesuffix("0.0")+"0.5"]
            wider=result[k.removesuffix("0.0")+"2.0"]
            require(r["percent"]+EPS>=other["percent"]>=wider["percent"]-EPS,"Display interval nesting")
    arcs={}
    for series,basket,months in (("F302","LN",late),("F302","wide",common),("CITIC","wide",common)):
        for radius in (.5,2.):
            for daily in (False,True):
                for a,b in zip(months,months[1:]):
                    require(nxt(a)==b,"No skip in arc comparison")
                    key="/".join((series,basket,a,b,"daily" if daily else "monthly",str(radius)))
                    arcs[key]=arc(tables[series],use,basket,a,b,daily,radius)
    return result,arcs


def two_month_floor(table,use,first,second,lead,radius):
    def side(m):
        f=[products(table,m,"LN",radius)]
        if lead:
            f.append(products(table,nxt(m),"LN",radius))
        xlo,xhi=(np.concatenate(z) for z in zip(*f,strict=True))
        # A fixed day-rate background is another nonnegative input column.
        days=d.duration(m)
        return np.r_[xlo,days],np.r_[xhi,days],float(use[m]["value"])
    ulo,uhi,u=side(first)
    vlo,vhi,v=side(second)
    low=min(vlo/uhi)
    high=max(vhi/ulo)
    lower=max(0.,(v-radius-high*(u+radius))/(v+high*u),(low*(u-radius)-v-radius)/(v+low*u))
    return lower



def canonical(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
                             separators=(",", ":"),allow_nan=False).encode("utf8")).hexdigest()


def stamp():
    p=read(REG)
    require(p["id"]==917 and set(p["private"])=={"design","check","receipt","pair_code","pair_receipt"},
            "Registered historical comparison")
    return canonical(fingerprints(FILES))


def legacy(lab,spec):
    expected=spec["private"]
    receipts=[p for p in lab.glob("*/*/*/签收.json") if p.resolve().is_relative_to(lab)
              and digest(p)==expected["receipt"]]
    require(len(receipts)==1,"Find the one sealed earlier local result")
    receipt=receipts[0]
    folder=receipt.parent
    proof=folder/"两月界.json"
    require(digest(folder/"登记.md")==expected["design"] and digest(folder/"check.py")==expected["check"]
            and digest(folder/"pair_verify.py")==expected["pair_code"] and digest(proof)==expected["pair_receipt"],
            "Preserve original registration, code and stored algebraic check")
    return read(receipt),read(proof)


def direct_checks(tables,use,recipes,pair):
    _, months=cohorts(tables,use)
    witnessed={}
    for lag in (False,True):
        for half in (0.,.5,2.):
            p,(a,b)=max((two_month_floor(tables["F302"],use,a,b,lag,half),(a,b))
                        for a,b in itertools.combinations(months,2))
            label=f"F302/late/LN/per_day/free/{'lead/lead_overlap' if lag else 'same/all'}/{half}"
            original=pair["summary"][label]
            require(abs(original["pct"]-100*p)<EPS and abs(recipes[label]["percent"]-100*p)<EPS
                    and original["support"]==[a,b],"Two-month ratio bound equals the full LP")
            witnessed[label]=p*100
    require(len(witnessed)==len(pair["summary"])==6,"All registered independent certificates")
    return witnessed


def verify_original(old,recipes,arcs,clock,source,hashes):
    require(old["clock"]==clock and old["source"]==source and old["hashes"]==hashes
            and old["arcs"]==arcs and set(old["recipes"])==set(recipes),"Common sealed material and clock data")
    for key,r in recipes.items():
        orig=old["recipes"][key]
        # Some LP optima have multiple valid witnesses.
        require(abs(r["percent"]-orig["percent"])<EPS and
                all(r[k]==orig[k] for k in ("n","first","last","fits_onepct","fits_print","proof")),
                "Original classification and minimum: "+key)


def round6(x):
    return round(float(x),6)


def summarize(recipes,arcs,clock,material_before_next,direct):
    def group(source,tag,basket,mode,free=False):
        stem=f"{source}/{tag}/{basket}/{mode}/{'free' if free else 'firm'}"
        all_=recipes[f"{stem}/same/all/0.5"]
        side=recipes.get(f"{stem}/lead/lead_overlap/0.5")
        common=recipes.get(f"{stem}/same/lead_overlap/0.5",all_)
        lead=None if side is None else [side["n"],round6(side["percent"])]
        return [[all_["n"],round6(all_["percent"])], [common["n"],round6(common["percent"])], lead]

    late={}
    for basket in TYPES:
        for mode in MODES:
            late[f"{basket}/{mode}"]=group("F302","late",basket,mode)
    for mode in ("zero","per_day"):
        late[f"LN/{mode}/free"]=group("F302","late","LN",mode,True)
    time={f"{tag}/{mode}":group("F302",tag,"LN",mode) for tag in ("first5","second5")
          for mode in ("zero","per_day","per_month")}
    editions={code:group(code,tag,"LN","per_day")
              for code,tag in (("20250426","early"),("20250920","early"),("SMM","early"),
                               ("20260223","late"),("F309","late"))}
    material={f"{code}/{mode}":group(code,"common","wide",mode)
              for code in ("F302","CITIC") for mode in ("zero","per_day","other_nonnegative")}
    growth={}
    for source,basket in (("F302","LN"),("F302","wide"),("CITIC","wide")):
        for units in ("monthly","daily"):
            rg=[r for k,r in arcs.items() if k.startswith(f"{source}/{basket}/") and k.endswith(f"/{units}/0.5")]
            growth[f"{source}/{basket}/{units}"]=[len(rg),sum(r["unit_possible"] for r in rg),
                                                 sum(r["elasticities"] is not None for r in rg)]
    display=[(r,recipes[key.removesuffix("0.5")+"2.0"]) for key,r in recipes.items() if key.endswith("/0.5")]
    return dict(main=late,blocks=time,issue=editions,common=material,growth=growth,
                next_clock=[clock["late"]["months"],clock["late"]["strict"],clock["late"]["before"],
                            clock["late"]["before_next"],material_before_next],
                widths=[len(display),sum(a["fits_onepct"]!=b["fits_onepct"] for a,b in display),
                        sum(a["fits_print"]!=b["fits_print"] for a,b in display)],
                direct={k:round6(x) for k,x in direct.items()},computed=[len(recipes),len(arcs)])


def run(lab):
    lab=lab.resolve(strict=True)
    require(not lab.is_relative_to(ROOT),"Authorized private archive")
    source=stamp()
    spec=read(REG)
    old,pair=legacy(lab,spec)
    (tables,use,rows_info,clock,material_next),hashes=inspect_sources(lab)
    recipes,arcs=compute(tables,use)
    verify_original(old,recipes,arcs,clock,rows_info,hashes)
    direct=direct_checks(tables,use,recipes,pair)
    aggregate=summarize(recipes,arcs,clock,material_next,direct)
    require(source==stamp(),"Code and inputs frozen for replay")
    return dict(id=917,source=source,editions=2,model_solves=0,private=spec["private"]["receipt"],
                aggregate=aggregate,aggregate_sha256=canonical(aggregate))


def verify(value):
    spec=read(REG)
    require(set(value)=={"id","source","editions","model_solves","private","aggregate","aggregate_sha256"}
            and value["id"]==917 and value["source"]==stamp()
            and value["editions"]==2 and value["model_solves"]==0
            and value["private"]==spec["private"]["receipt"],"Signed portable source and private replay")
    a=value["aggregate"]
    require(set(a)=={"main","blocks","issue","common","growth","next_clock","widths","direct","computed"}
            and value["aggregate_sha256"]==canonical(a) and a["computed"]==[252,60]
            and a["next_clock"]==[14,10,0,7,0] and a["widths"]==[84,0,0],
            "Controls, immutable aggregate and release timing")
    require(set(a["main"])=={f"{b}/{m}" for b in TYPES for m in MODES}|{"LN/zero/free","LN/per_day/free"}
            and set(a["blocks"])=={f"first5/{m}" for m in MODES[:3]}|{f"second5/{m}" for m in MODES[:3]}
            and set(a["common"])=={f"{c}/{m}" for c in ("F302","CITIC")
                                   for m in ("zero","per_day","other_nonnegative")},
            "Complete preregistered product, timing and background arms")
    for tag,sample in (("main",10),("blocks",5),("common",4)):
        for name,values in a[tag].items():
            require(len(values)==3 and all(len(x)==2 and x[0]==sample and 0<=x[1]<100 for x in values),
                    "Fixed sample within arm")
            if name.endswith("other_nonnegative"):
                require(values==[[sample,0.]]*3,"Permitted nonnegative free remainder")
    require(all(r[1]>1 for key,rr in a["main"].items() if not key.endswith("other_nonnegative") for r in rr)
            and a["common"]["F302/per_day"][0][1]<1<a["common"]["CITIC/per_day"][2][1],
            "Main exclusion and separate four-month scope sensitivity")
    require(set(a["issue"])=={"20250426","20250920","SMM","20260223","F309"} and
            all(len(v)==3 and v[1][0]==v[2][0]<=v[0][0] for v in a["issue"].values()),
            "No comparison at a different lead sample")
    require(a["growth"]=={"F302/LN/monthly":[9,0,7],"F302/LN/daily":[9,0,9],
                "F302/wide/monthly":[3,2,2],"F302/wide/daily":[3,2,3],
                "CITIC/wide/monthly":[3,0,3],"CITIC/wide/daily":[3,0,3]},
            "Same-coefficient growth contrast rather than structural slopes")
    require(len(a["direct"])==6 and all(2.89<x<2.91 for x in a["direct"].values()),
            "Direct bound and wider printing")
    return a["main"]["LN/per_day/free"]


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--lab",type=Path)
    cli.add_argument("--publish",action="store_true")
    opt=cli.parse_args()
    require(opt.lab is not None or not opt.publish,"Publication requires both authorized data editions")
    value=run(opt.lab) if opt.lab else read(PUBLIC)
    counts=verify(value)
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,value)
    elif opt.lab and PUBLIC.exists():
        require(read(PUBLIC)==value,"Do not overwrite frozen receipt")
    print("Validated #917",counts)


if __name__=="__main__":
    main()

