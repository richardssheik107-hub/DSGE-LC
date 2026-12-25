"""#448. Fixed monthly output links, weekly survey boundaries and denominator timing."""
import argparse
from calendar import monthrange
from collections import Counter
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     intake, mapped, months, private_directory, read, require, rows, write_json)

DOC = ROOT/"references/lc_evidence_live_inventory_clock_20261225.json"
require(digest(DOC, True) == "25a6e094f9941917a795335fee65276e605a50430f0bd65c002233cd09721e13",
        "Calendar design changed")
P = read(DOC)
OUT = VERIFY/DOC.name
CERTS = {k:VERIFY/(k+".json") for k in P["inputs_lf"]}
INDEX = ROOT/"references/lc_evidence_cross_outlook_20261220.json"
FILES = [DOC, *CERTS.values(), INDEX, Path(__file__).resolve(), ROOT/"tests/test_lc_live_inventory_clock.py"]
LEVELS = months(*P["calendar"])
ALL = [P["warmup"], *LEVELS]
EARLY = [t for t in LEVELS[1:] if t!=P["not_scored"]]
PREV = dict(zip(ALL[1:],ALL))
Q = tuple(P["series"])
TOL = P["tol"]
RESULTS = ("steel", "last", "cross", "middle", "tail", "daily_steel", "daily_last", "aligned",
           "growth_effect", "denominator_effect")
EDGE = ("interpolated", "timing", "remaining", "lower", "upper", "common_low", "common_high")
ART = ("labels.csv","flows.csv","moments.csv","witness.csv")


def receipt_check(r):
    spec = P["release_projection"]
    payload = {k:v for k,v in r.items() if k!="sha256_lf"}
    packed = json.dumps(payload,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))
    require(hashlib.sha256(packed.encode()).hexdigest()==spec["without_source_map_sha256"],
            "Unchanged survey moments and private records")
    original = dict(r,sha256_lf={**r["sha256_lf"],**spec["original_source_entries"]})
    rendered = json.dumps(original,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    require(hashlib.sha256(rendered.encode()).hexdigest()==P["inputs_lf"][spec["key"]],
            "Exact #446 original audit reconstruction")


def pin():
    spec = P["release_projection"]
    for tag,expected in (("post_registration",P["post_registration"]["first_sha256_lf"]),
                         ("release_projection",spec["preceding_registration_lf"])):
        prefix = DOC.read_text(encoding="utf8").split(',\n  "'+tag+'"')[0]+'\n}\n'
        require(hashlib.sha256(prefix.encode()).hexdigest()==expected,"Registration "+tag)
    for k,path in CERTS.items():
        accepted = {P["inputs_lf"][k]}
        if k==spec["key"]:
            accepted.add(spec["release_lf"])
            receipt_check(read(path))
        require(digest(path, True) in accepted, "Changed "+k)
    require(digest(INDEX, True)==P["old_index_lf"], "Changed steel bulletin catalogue")


def near(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=TOL)


def table(key,folder,file):
    receipt = read(CERTS["lc_evidence_"+key+"_20261225"])
    return rows(folder/file, receipt["local_sha256"][file])


def panel(study,version):
    pin()
    home = study/"第一阶段_产业依据与方程检验/研究复核"
    run = study/"真实校准_20261225"
    rows446 = table("live_survey_balance",study/"实据校核_20261225"/("厂库流量"+version),"balance.csv")
    market = mapped(table("emp_market",run/("市场"+version),"monthly.csv"),"month")
    routes = mapped(table("emp_routes",run/("工艺"+version),"routes.csv"),"month")
    x = study/"生产决策_20261220/Mysteel/monthly.csv"
    raw = mapped(rows(x,read(INDEX)["private_sha256"][x.name]),"month")
    later = table("forecast_extension",study/"改期与市场_20261225/排产延续A/核验","monthly.csv")
    raw.update(mapped(later,"month"))
    weekly = {date.fromisoformat(r["date"]):float(r["smelter_t"]) for r in intake(home,"lc_inventory.csv")}
    output = {date.fromisoformat(r["date"]):float(r["total_t"]) for r in intake(home,"weekly_production.csv")}
    monthly = mapped(intake(home,"monthly_context.csv"),"month")
    require(len(weekly)==118 and len(output)==111 and min(*weekly.values(),*output.values())>0.,
            "Unique positive weekly records")
    require(float(raw[P["broad_month"]]["actual_half_t"])==P["broad_half"], "Display precision")
    steel = {t:float(market[t]["mysteel"]) for t in LEVELS}
    q = dict(steel={t:float(raw[t]["actual_t"]) for t in ALL},
             primary={t:float(routes[t]["primary_t"]) for t in ALL},
             including_recycling={t:float(routes[t]["total_t"]) for t in ALL},
             worksheet={t:float(monthly[t]["lc_output_t"]) for t in ALL})
    require(tuple(q)==Q and min(min(a.values()) for a in q.values())>0., "Output scope")
    require([t for t in ALL if q["worksheet"][t]!=q["including_recycling"][t]]==[ALL[0]],
            "Keep the warmup production vintages separate")
    for t in LEVELS:
        d = date.fromisoformat(market[t]["smm_label"])
        require(d==max(k for k in weekly if ym(k)==t) and d.isoformat()==monthly[t]["inventory_on"]
                and market[t]["published"][:7]>t, "Reference versus report month")
        near([float(market[t]["smm"]),float(monthly[t]["smelter_t"])],[weekly[d]]*2)
    for name in Q[:3]:
        for prefix in ("","smm_"):
            sample = [r for r in rows446 if r["series"]==prefix+name and int(r["initial"])]
            require([r["month"] for r in sample]==EARLY, "Fixed #446 dates")
            for s in sample:
                t,p=s["month"],s["previous"]
                require(PREV[t]==p and s["forecast"][:10]<s["quote"]<s["output_release"][:10],
                        "Plan and realization")
                I = lambda a: float(market[a]["smm"]) if prefix else steel[a]
                near([float(s[k]) for k in ("q0","q1","i0","i1")],[q[name][p],q[name][t],I(p),I(t)])
    return q,steel,weekly,output


def ym(d):
    return d.isoformat()[:7]


def last_bracket(book,weekly,anchors):
    """Additional retrospective check. Never replace the pre-registered intake clocks."""
    import openpyxl
    require(digest(book)==P["book_sha256"], "Missing or changed source workbook")
    wb = openpyxl.load_workbook(book,read_only=True,data_only=True)
    try:
        sheet = wb["SMM碳酸锂周度产量库存&天数"]
        entries = [(x.date(),float(z)) for x,_,z in sheet.iter_rows(min_row=3,max_col=3,values_only=True)
                   if isinstance(x,datetime)]
    finally:
        wb.close()
    raw = dict(entries)
    require(len(entries)==len(raw)==len(weekly)+1 and all(raw[k]==v for k,v in weekly.items()),
            "Reconcile the historical extraction before adding a bracket")
    y = date.fromisoformat(P["post_registration"]["last_inventory_only"])
    x = max(weekly)
    t = LEVELS[-1]
    a = anchors[t]
    require(a["right"] is None and y in raw and raw[y]>0. and (y-x).days==14 and ym(y)>t,
            "Additional later observation")
    return {**anchors,t:dict(a,right=raw[y],right_label=y.isoformat(),gap=14,fraction=a["lag"]/14.)}


def days(t):
    return monthrange(*map(int,t.split("-")))[1]


def calendar(weekly,output,steel):
    dates = sorted(weekly)
    months_seen = {t:[d for d in dates if ym(d)==t] for t in ALL}
    label = {t:v[-1] for t,v in months_seen.items()}
    anchors,posted = {},[]
    for t in LEVELS:
        p = PREV[t]
        labels = months_seen[t]
        a,b = label[p],label[t]
        e = b.replace(day=days(t))
        r = e if b==e else next((k for k in dates if k>e),None)
        seq = [a,*labels]
        require(len(labels)>=3 and all(d in output for d in seq),"Distinct matched labels")
        delta = [(y-x).days for x,y in zip(seq,seq[1:])]
        complete = all(v==7 for v in delta) and [k for k in sorted(output) if a<=k<=b]==seq
        f = None if r is None else (0. if b==e else (e-b).days/(r-b).days)
        item = dict(month=t, previous_label=a.isoformat(), last_label=b.isoformat(),
                    right_label=r.isoformat() if r else "", gap=(r-b).days if r else None,
                    fraction=f, n=len(labels), lag=days(t)-b.day, steel=steel[t],
                    first=weekly[labels[0]], penultimate=weekly[labels[-2]], last=weekly[b],
                    right=weekly[r] if r else None, complete=int(complete),
                    weekly_output=sum(output[d] for d in labels) if complete else None)
        anchors[t]=item
        posted.append(item)
    paired = [t for t in EARLY if all(anchors[m]["gap"] is not None for m in (PREV[t],t))]
    short = [t for t in paired if all(anchors[m]["gap"] in (0,7) for m in (PREV[t],t))]
    actual = [t for t in EARLY if anchors[t]["complete"] and anchors[PREV[t]]["complete"]]
    groups = dict(original=EARLY, paired=paired, short=short, weekly=actual)
    require({k:len(v) for k,v in groups.items()}==P["windows"] and paired==EARLY[:-1],"Link support")
    gaps = Counter(x["gap"] for x in posted)
    steps = Counter((b-a).days for a,b in zip(dates,dates[1:]) if ym(b) in EARLY)
    counts = dict(levels=len(posted), readings=sum(k["n"] for k in posted), exact=gaps[0],
                  bracket7=gaps[7],bracket14=gaps[14],missing=gaps[None],
                  steps7=steps[7], steps8=steps[8], steps14=steps[14])
    require(sum(gaps.values())==sum(gaps[k] for k in [0,7,14,None]) and
            sum(steps.values())==sum(steps[k] for k in (7,8,14)), "Unexpected intervals")
    return anchors,label,groups,counts


def integrate(q,labels,t):
    a,b = labels[PREV[t]],labels[t]
    return q[PREV[t]]*((days(PREV[t])-a.day)/days(PREV[t]))+q[t]*b.day/days(t)


def coefficients(g,d):
    gc = g-g.mean()
    require(g.ndim==d.ndim==1 and len(g)==len(d)>=2 and np.isfinite([g,d]).all() and
            (d>0).all() and gc@gc>1.e-16, "Nondegenerate production growth")
    return gc/(d*(gc@gc))


def endpoints(w,prev,curr,n):
    """Each original endpoint enters once across every adjacent change."""
    a = np.zeros(n)
    np.add.at(a,prev,-w)
    np.add.at(a,curr,w)
    near(a.sum(),0.)
    return a


def edge_range(a,left,right):
    base = float(a@left)
    shifts = a*(right-left)
    return dict(lower=base+float(np.minimum(shifts,0.).sum()),
                upper=base+float(np.maximum(shifts,0.).sum()),
                common_low=min(base,float(a@right)),common_high=max(base,float(a@right)))


def joint(y,D):
    """Minimum max residual using one set of within-bracket fractions for all output measures."""
    k,n = D.shape
    A = np.column_stack((np.vstack((D,-D)), -np.ones(2*k)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*threads.*")
        fit = linprog(np.r_[np.zeros(n),1.], A_ub=A, b_ub=np.r_[-y,y],
                      bounds=[(0.,1.)]*n+[(0.,None)],method="highs-ds",
                      options=dict(threads=1,dual_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
    require(fit.success, "Joint endpoint optimization")
    f = np.clip(fit.x[:n],0.,1.)
    z = fit.ineqlin.marginals[k:]-fit.ineqlin.marginals[:k]
    z = z/max(1.,np.linalg.norm(z,1))
    upper = float(np.max(abs(y+D@f)))
    lower = float(z@y+np.minimum(0.,z@D).sum())
    near([upper,lower],[fit.fun]*2)
    return upper,f,z


def values(q,anchors,labels,chosen,paired):
    """Growth, calendar controls and the fixed-coefficient endpoint comparison."""
    prev = [PREV[t] for t in chosen]
    a = [LEVELS.index(p) for p in prev]
    b = [LEVELS.index(t) for t in chosen]
    use = sorted(set(a+b))
    get = lambda seq,k: np.array([anchors[t][k] for t in seq],float)
    M,L = get(LEVELS,"steel"),get(LEVELS,"last")
    left = np.array([q[p] for p in prev])
    right = np.array([q[t] for t in chosen])
    g = right/left-1.
    w = coefficients(g,left)
    z = endpoints(w,a,b,len(LEVELS))
    inc = L[b]-L[a]
    first,pen = get(chosen,"first"),get(chosen,"penultimate")
    daily = (1.+g)*np.array([days(p)/days(t) for p,t in zip(prev,chosen)])-1.
    u = coefficients(daily,left)
    base = np.array([integrate(q,labels,p) for p in prev])
    matched = np.array([integrate(q,labels,t) for t in chosen])
    g1 = matched/base-1.
    changed = np.array([coefficients(v,d)@inc for v,d in ((g,left),(g,base),(g1,left),(g1,base))])
    before,d_only,g_only,both = changed
    v = dict(steel=w@(M[b]-M[a]),last=w@inc,cross=w@(first-L[a]),
             middle=w@(pen-first),tail=w@(L[b]-pen),daily_steel=u@(M[b]-M[a]),
             daily_last=u@inc,aligned=both,growth_effect=(g_only-before+both-d_only)*.5,
             denominator_effect=(d_only-before+both-g_only)*.5)
    near([v["steel"],v["last"],v["last"],both],
         [z@M,z@L,v["cross"]+v["middle"]+v["tail"],before+v["growth_effect"]+v["denominator_effect"]])
    impact = None
    if paired:
        S = [LEVELS[i] for i in use]
        f = get(S,"fraction")
        F = get(S,"right")
        require(np.isfinite(f).all() and ((0.<=f)&(f<=1.)).all(), "No extrapolation")
        impact = np.zeros(len(LEVELS))
        impact[use]=z[use]*(F-L[use])
        daily_end = z[use]@(L[use]+f*(F-L[use]))
        v.update(interpolated=daily_end,timing=v["last"]-daily_end,remaining=daily_end-v["steel"],
                 **edge_range(z[use],L[use],F))
        near(v["last"]-v["steel"],v["timing"]+v["remaining"])
        require(v["lower"]-TOL<=daily_end<=v["upper"]+TOL and v["lower"]-TOL<=v["common_low"]
                <=v["common_high"]<=v["upper"]+TOL,"Contained bounds")
    rows_local = [dict(month=t,previous=p,q0=left[i],q1=right[i],integral0=base[i],integral1=matched[i],
                       g=g[i],daily=daily[i],g1=g1[i],w=w[i],increment=inc[i],
                       stock_change=M[b[i]]-M[a[i]]) for i,(p,t) in enumerate(zip(prev,chosen))]
    return {k:float(x) for k,x in v.items()},impact,rows_local

def dependencies(anchors,t):
    touched = {PREV[t],t}
    return touched|{anchors[p]["right_label"][:7] for p in touched if anchors[p]["right_label"]}


def flag(v,common=False,zero=False):
    l,h = ("common_low","common_high") if common else ("lower","upper")
    target = 0. if zero else v["steel"]
    return bool(v[l]-TOL <= target <= v[h]+TOL)


def reverse(v):
    return bool(v["last"]*v["steel"]<0.)


def status(tests):
    checks = list(tests)
    require(len(checks)>0,"No statuses")
    return "all" if all(checks) else "mixed" if any(checks) else "none"


def weekly_comparison(a,chosen):
    prev = [PREV[t] for t in chosen]
    x = np.array([a[t]["weekly_output"] for t in prev])
    y = np.array([a[t]["weekly_output"] for t in chosen])
    w = coefficients(y/x-1.,x)
    return float(w@np.array([a[t]["last"]-a[p]["last"] for p,t in zip(prev,chosen)]))


def compute(study,version,book):
    q,steel,weekly,output = panel(study,version)
    anchors,labels,groups,counts = calendar(weekly,output,steel)
    pairs=groups["paired"]
    cases = {**groups,"lower_display":pairs,"upper_display":pairs}
    for m in sorted(set().union(*(dependencies(anchors,t) for t in pairs))):
        cases["delete_"+m] = [t for t in pairs if m not in dependencies(anchors,t)]
    receipt = read(CERTS["lc_evidence_live_survey_balance_20261225"])["series"]
    raw = dict(zip(ART,([dict(archive="intake",**r) for r in anchors.values()],[],[],[]),strict=True))
    results,joints = {},{}
    # Complete all original cases with the previously frozen extraction first.
    cases["additional"] = EARLY
    use = anchors
    for case,chosen in cases.items():
        if case=="additional":
            use=last_bracket(book,weekly,anchors)
            raw["labels.csv"].append(dict(archive="post_registration",**use[LEVELS[-1]]))
        paired = case not in ("original","weekly")
        results[case]={}
        ys,ds=[],[]
        for k in Q:
            variant = q[k].copy()
            if k=="steel" and case in ("lower_display","upper_display"):
                variant[P["broad_month"]] += (-1. if case=="lower_display" else 1.)*P["broad_half"]
            v,coord,records = values(variant,use,labels,chosen,paired)
            if case=="additional":
                near([v[field] for field in RESULTS],[results["original"][k][field] for field in RESULTS])
            results[case][k] = v
            if case=="original" and k in Q[:3]:
                b=receipt[k]
                require(round(v["steel"],4)==b["initial"]["values"]["stock_slope"] and
                        round(v["last"],4)==b["weekly"]["stock_slope"], "Reproduce #446")
            if paired and k in Q[:3]:
                ys.append(v["last"]-v["steel"])
                ds.append(coord)
            raw["flows.csv"].extend(dict(case=case,series=k,**r) for r in records)
        if paired:
            best,f,z = joint(np.array(ys),np.array(ds))
            joints[case] = best
            for j,t in enumerate(LEVELS):
                raw["witness.csv"].append(dict(case=case,month=t,fraction=f[j],value=best,
                         **{"dual_"+k:z[r] for r,k in enumerate(Q[:3])},
                         **{"effect_"+k:ds[r][j] for r,k in enumerate(Q[:3])}))
        for k,v in results[case].items():
            measured = weekly_comparison(anchors,chosen) if case=="weekly" and k=="worksheet" else None
            raw["moments.csv"].append(dict(case=case,series=k,n=len(chosen),
                                           **{field:v.get(field) for field in RESULTS+EDGE},weekly=measured))
        near([results[case]["worksheet"][k] for k in ("steel","last")],
             [results[case]["including_recycling"][k] for k in ("steel","last")])
    both = ("lower_display","paired","upper_display")
    drops = [k for k in cases if k.startswith("delete_")]
    measured = weekly_comparison(anchors,groups["weekly"])
    q7 = results["weekly"]["worksheet"]
    diagnostics = dict(
        additional_sign=status(v["interpolated"]*v["last"]>0. for v in results["additional"].values()),
        additional_zero=status(flag(v,zero=True) for v in results["additional"].values()),
        additional_target=status(flag(v) for v in results["additional"].values()),
        additional_joint=bool(joints["additional"]<=TOL),
        original_reversal=status(reverse(v) for v in results["original"].values()),
        short_reversal=status(reverse(v) for v in results["short"].values()),
        short_zero=status(flag(v,zero=True) for v in results["short"].values()),
        short_target=status(flag(v) for v in results["short"].values()),
        short_joint=bool(joints["short"]<=TOL),
        broad_reversal=status(reverse(results[k]["steel"]) for k in both),
        broad_zero=status(flag(results[k]["steel"],zero=True) for k in both),
        broad_target=status(flag(results[k]["steel"]) for k in both),
        broad_joint=status(joints[k]<=TOL for k in both),
        delete_joint=status(joints[k]<=TOL for k in drops),
        weekly_same_sign=bool(q7["last"]*measured>0.),
        integral_same_sign=bool(q7["aligned"]*measured>0.))
    summary={}
    for k in Q:
        v = results["paired"][k]
        summary[k] = dict(**{s:round(v[s],2) for s in RESULTS+EDGE},
                           attainable=flag(v),zero=flag(v,zero=True),uniform=flag(v,common=True),
                           short_reverse=reverse(results["short"][k]),short_target=flag(results["short"][k]),
                           short_zero=flag(results["short"][k],zero=True),
                           delete_reversal=status(reverse(results[a][k]) for a in drops),
                           delete_zero=status(flag(results[a][k],zero=True) for a in drops),
                           delete_target=status(flag(results[a][k]) for a in drops))
    result=dict(counts=counts,windows=P["windows"],deleted_groups=len(drops),paired=summary,
                joint_distance=round(joints["paired"],2),joint_match=bool(joints["paired"]<=TOL),
                diagnostics=diagnostics,records={k:len(t) for k,t in raw.items()})
    return result,raw


def validate(r):
    pin()
    check_hashes(r,FILES)
    require(set(r)=={"sha256_lf","counts","windows","deleted_groups","paired","joint_distance",
                     "joint_match","diagnostics","records","local_sha256"}
            and r["windows"]==P["windows"] and list(r["paired"])==list(Q), "Aggregate schema")
    require(r["counts"]==dict(levels=15,readings=63,exact=3,bracket7=9,bracket14=2,missing=1,
                              steps7=51,steps8=1,steps14=2),"Calendar")
    require(r["deleted_groups"]==15 and set(r["local_sha256"])==set(r["records"])==set(ART)
            and all(len(h)==64 and set(h)<=set("0123456789abcdef") for h in r["local_sha256"].values())
            and r["records"]["moments.csv"]==4*(7+r["deleted_groups"])
            and r["records"]["labels.csv"]==16 and r["records"]["witness.csv"]==15*(5+r["deleted_groups"])
            and 0<r["records"]["flows.csv"]<4*(7+r["deleted_groups"])*13,"Only hashes and counts")
    status_keys = {"original_reversal","short_reversal","short_zero","short_target","broad_reversal",
                   "broad_zero","broad_target","broad_joint","delete_joint"}
    status_keys.update(("additional_sign","additional_zero","additional_target"))
    checks = {"short_joint","weekly_same_sign","integral_same_sign","additional_joint"}
    d = r["diagnostics"]
    require(set(d)==status_keys|checks and all(d[k] in ("all","mixed","none") for k in status_keys)
            and all(type(d[k]) is bool for k in checks),"No nested exact comparisons")
    require(type(r["joint_match"]) is bool and 0.<=r["joint_distance"]==round(r["joint_distance"],2)
            and (not r["joint_match"] or r["joint_distance"]==0.),"Joint gaps")
    for v in r["paired"].values():
        flags = ("attainable","zero","uniform","short_reverse","short_target","short_zero")
        omit = ("delete_reversal","delete_zero","delete_target")
        require(set(v)==set(RESULTS+EDGE+flags+omit) and
                all(type(v[k]) is float and np.isfinite(v[k]) and v[k]==round(v[k],2) for k in RESULTS+EDGE)
                and all(type(v[k]) is bool for k in flags)
                and all(v[k] in ("all","mixed","none") for k in omit),"Only rounded paired statistics")
        require(v["lower"]<=v["interpolated"]<=v["upper"] and
                v["lower"]<=v["common_low"]<=v["last"]<=v["common_high"]<=v["upper"],
                "Nested endpoint bands")
        require((not v["uniform"] or v["attainable"]) and (not r["joint_match"] or v["attainable"]),
                "Wider set or repeated total must be feasible")
        error=max(abs(v["last"]-v["cross"]-v["middle"]-v["tail"]),
                  abs(v["last"]-v["interpolated"]-v["timing"]),
                  abs(v["interpolated"]-v["steel"]-v["remaining"]),
                  abs(v["aligned"]-v["last"]-v["growth_effect"]-v["denominator_effect"]))
        require(error<=.0200001,"Rounded decomposition")
    return r


def run(study,version,dest,book):
    require(not dest.resolve().is_relative_to(ROOT),"Private destination must be outside the repository")
    r,raw=compute(study,version,book)
    return validate(finish(private_directory(dest),dict(sha256_lf=fingerprints(FILES),**r),raw))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--study",type=Path,required=True)
    cli.add_argument("--book",type=Path,required=True)
    cli.add_argument("--version",choices=("A","B"),required=True)
    cli.add_argument("--dest",type=Path,required=True)
    cli.add_argument("--public",action="store_true")
    args=cli.parse_args()
    result=run(args.study,args.version,args.dest,args.book)
    if args.public:
        write_json(OUT,result)
    elif OUT.exists():
        require(result==read(OUT),"Unexpected replay result")
    print("Version",args.version,"verified",result["records"])
