"""#912. Original frozen D states at natural-month handoffs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import delivery_previous_survey as survey
from . import dispatch_dated_inputs as dated, dispatch_forecast_inputs as forecast
from . import dispatch_dependence as dependence, dispatch_commit_inputs as paths
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/"references/lc_evidence_dispatch_hours_reset_20261230.json"
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([
    *survey.FILES, *dated.FILES, *paths.FILES, *forecast.FILES, *dependence.FILES, dependence.PUBLIC,
    REG, Path(__file__).resolve(), ROOT/"docs/912_lc_dispatch_hours_reset.md",
    ROOT/"tests/test_lc_dispatch_hours_reset.py",
]))
EPS = 1e-10
NAMES = ("output","stock","free","reserve","paid","outstanding","ore_sc","ore_mica","plan")
GROUPS = {"observed_scope": (0,1), "stock_split": (2,3,4), "ore": (6,7), "all": tuple(range(8))}
MODES = ("early", "score_unrestricted", "score")
SCALES = ("common_new_denominator", "different_conversion")
EXPANSIONS = ("2024-11","2025-02")


def month(m, k):
    return survey.month_offset(m, k)


def same(a, b):
    np.testing.assert_allclose(a,b,rtol=0,atol=EPS)


def load_state(m, X):
    prev, due = X[:,5], X[:,19]
    older = (due-(1-m.late)*prev)/m.late
    reserve = m.e*due/m.loss
    _, paid = dated.solver.model.cohorts(m,X)
    free = X[:,18]
    stock = free+reserve+paid
    outstanding = prev+m.late*older+paid
    ore = (1+X[:,25:27])*m.feed0
    return np.column_stack((X[:,4],stock,free,reserve,paid,outstanding,ore,X[:,17]))


def trace(t,k,X,V,j,base):
    m = t.m
    require(m.title_excluded == 0 and set(m.feed0 > 0) == {True}, "Same paid stock and own ore scope")
    levels = {base:(load_state(m,X[0]), [()])}
    for q in range(j+1):
        state = X[q+1].reshape(-1,8,27)
        out = load_state(m,state[:,0])
        rolled = load_state(m,state.reshape(-1,27))
        same(rolled, np.repeat(out,8,axis=0))
        z = t.allocation(X[q],V[q])
        own = np.column_stack((z["q"], z["plant_stock"], z["inv"], z["client"]+z["earmarked"],
                               z["held"], z["c"]+m.late*X[q][:,5]+z["held"],
                               (1+z["raw_end"])*m.feed0,z["planned"]))
        same(out,own)
        codes = [(k,*np.unravel_index(i,(8,)*q)) if q else (k,) for i in range(len(out))]
        levels[month(base,q+1)] = (out,codes)
    return levels


def collect(lab, edition):
    study = lab.parent.parent
    old, root = (study/d for d in ("交付与存量_20261226", "交付与货权_20261227"))
    book = survey.panel(study,old)
    data = forecast.load(study,edition)
    historical=read(lab/"dependence811"/f"{edition}.json")
    reference=read(dependence.PUBLIC)
    dependence.verify(reference)
    require(dependence.canonical(historical)==reference["archive"],"Signed #811 calendar")
    first=tuple(historical["months"])
    quote=dict(zip(data["dates"], (data["clock"][m] for m in data["dates"]), strict=True))
    docs={}
    for day,k,j,t,(X,V),seal,_,key in dated.stream(old,root,edition,0,1):
        base=key["month"]
        root_info=book["months"][base]["anchor"]
        root_q, root_i = (root_info[name]["value"] for name in ("output","stock"))
        with dated.solver.model.installed(t,"both"):
            trace_=trace(t,k,X,V,j,base)
            q0=t.m.c0.q
            same(trace_[base][0][0,:2], [q0,key["cover"]*q0])
            same(key["cover"],root_i/root_q)
        if k==0:
            docs[day]=dict(base=base,j=j,root=[root_q,root_i],root_q0=q0,trace={},seals=[],
                           evidence={name:{f:root_info[name][f] for f in ("published","safe_day","half")}
                                     for name in ("output","stock")})
        item=docs[day]
        require((base,j,root_q,root_i,q0)==(item["base"],item["j"],*item["root"],item["root_q0"]),
                "Same opening data and fixed model unit for all pairs")
        for m,(a,codes) in trace_.items():
            table=item["trace"].setdefault(m,[[],[]])
            table[0].append(a)
            table[1].extend(codes)
        item["seals"].append(seal)
    require(tuple(docs)==tuple(dated.DAYS) and len(first)==20,"Original calendar and memberships")
    for row in docs.values():
        row["trace"]={m:(np.concatenate(a),c) for m,(a,c) in row["trace"].items()}
    return docs,first,book["input_sha256"],quote,data["sha256"]


def labels(base, stop, code):
    slots={month(base,k) : int(c) for k,c in enumerate(code,1)}
    require(not slots or max(slots)==stop,"Innovation date aligns with end-of-month state")
    return slots


def overlap(old_base,new_base,stop,old,new):
    a=[labels(old_base,stop,z) for z in old]
    b=[labels(new_base,stop,z) for z in new]
    shared=set(a[0]) & set(b[0])
    good=np.array([[all(x[f]==y[f] for f in shared) for y in b] for x in a])
    return good, sorted(shared)


def reduce(delta, good):
    change=delta[good]
    require(len(change)>0,"Common history has support")
    minima=np.min(np.abs(change),axis=0)
    bounds=np.column_stack((change.min(0),change.max(0)))
    witnesses={}
    for name,ids in GROUPS.items():
        worst=np.max(np.abs(change[:,ids]),axis=1)
        where=int(np.argmin(worst))
        # Independent min/max threshold equivalence, not minima at inconsistent paths.
        lower=float(worst[where])
        require(np.any(np.all(abs(change[:,ids])<=lower,axis=1)), "Same state pair")
        require(not np.any(np.all(abs(change[:,ids])<lower,axis=1)),"Minimal worst-coordinate move")
        witnesses[name]=dict(minimum=lower, selected=change[where].tolist(),
                             within_1pct=int((worst<=.01).sum()))
    return dict(n=len(change), bounds=bounds.tolist(), minimum=minima.tolist(), joint=witnesses)


def compare(docs,first,quotes):
    result={}
    for day in first:
        nxt=month(day,1)
        one,two=docs[day],docs[nxt]
        q0=one["root_q0"]
        same(q0,two["root_q0"])
        oldQ,oldS=np.asarray(one["root"])
        newQ,newS=np.asarray(two["root"])
        start=two["base"]
        require(one["base"]<=start<day and start in one["trace"],"Same month early handoff")
        touch=one["trace"][start][0]/q0
        new=two["trace"][start][0]/q0
        old=one["trace"][one["base"]][0]/q0
        same(old[:,:2],np.broadcast_to([1.,oldS/oldQ],old[:,:2].shape))
        same(new[:,:2],np.broadcast_to([1.,newS/newQ],new[:,:2].shape))
        diff_early=new[None,:,:]-touch[:,None,:]
        # With its original survey output convention, the newer root is (newQ,newS).
        # Display in the *old* opening actual output denominator. Separates observed
        # update, carried policy step and mechanical renormalization.
        obs=np.asarray([newQ-oldQ,newS-oldS])/oldQ
        drift=touch[:,:2]-old[0,:2]
        renorm=new[0,:2]*(newQ/oldQ-1)
        same(diff_early[:,0,:2]+renorm,obs[None,:]-drift)
        left,lc=one["trace"][day]
        right,rc=two["trace"][day]
        diff=(right[None,:,:]-left[:,None,:])/q0
        allowed,shared=overlap(one["base"],two["base"],day,lc,rc)
        require(bool(shared) and shared[-1]==day,"Matched realized month occurs in both trees")
        allowed_n=int(allowed.sum())
        require(allowed_n*8**len(shared)==len(lc)*len(rc),"Complete shared innovation support")
        unconstrained=np.ones(diff.shape[:2],dtype=bool)
        cutoff=quotes[nxt]["cutoff"].isoformat()
        visible={key:value["safe_day"]<cutoff for key,value in two["evidence"].items()}
        previous_stock=quotes[nxt]["previous_stock_public"]
        result[day]={"next":nxt,"reset_boundary":start,"old_survey":one["base"],
                     "old_to_reopen_steps":len([d for d in one["trace"] if one["base"]<d<=start]),
                     "clock":{"new_root_strict_before_target_cutoff":visible,
                              "adjacent_scored_stock_strict_before_target_cutoff":
                                  previous_stock is not None and previous_stock.isoformat()<cutoff},
                     "early":reduce(diff_early,np.ones(diff_early.shape[:2],dtype=bool)),
                     "score":reduce(diff,allowed), "score_unrestricted":reduce(diff,unconstrained),
                     "shared":shared,
                     "reported_anchor_change":obs.tolist(),
                     "normalization_shift":renorm.tolist(),
                     "carried_change_range":np.column_stack((drift.min(0),drift.max(0))).tolist()}
    return result


def summary(details):
    result={}
    for label in ("early","score_unrestricted","score"):
        m=np.asarray([r[label]["minimum"] for r in details.values()])
        g={key:np.asarray([r[label]["joint"][key]["minimum"] for r in details.values()]) for key in GROUPS}
        result[label]={"pairs":sum(r[label]["n"] for r in details.values()),
                       "fields":{name:(int((x>EPS).sum()),int((x>.01).sum()),float(np.median(x)),float(x.max()))
                                 for name,x in zip(NAMES,m.T,strict=True)},
                       "joint":{name:(int((x>EPS).sum()),int((x>.01).sum()),float(np.median(x)),float(x.max()))
                                for name,x in g.items()}}
    result["steps"]=dict(Counter(z["old_to_reopen_steps"] for z in details.values()))
    result["clock"]={name:sum(z["clock"]["new_root_strict_before_target_cutoff"][name] for z in details.values())
                     for name in ("output","stock")}
    result["clock"]["adjacent_stock"]=sum(z["clock"]["adjacent_scored_stock_strict_before_target_cutoff"] for z in details.values())
    return result


def edition(lab, ed):
    d,first,s,q,f=collect(lab, ed)
    out=compare(d,first,q)
    evidence=dict(survey=s, forecasts=f, boards=dependence.canonical([r["seals"] for r in d.values()]))
    return out,evidence, sensitivity(d, first)



def convert_pair(left, right, model_q0, reported_old, reported_new):
    """Common model unit, a denominator control, and a different-conversion counterfactual."""
    require(min(model_q0, reported_old, reported_new) > 0, "Positive pre-registered opening scales")
    left, right = np.asarray(left), np.asarray(right)
    ratio = reported_new/reported_old
    common = (right[None,:,:]-left[:,None,:])/model_q0
    return (common, common/ratio, (ratio*right[None,:,:]-left[:,None,:])/model_q0)


def checked_mask(a, b, end, x, y):
    good, shared = overlap(a,b,end,x,y)
    left, right = len(x[0]), len(y[0])
    # Each history ends at the same date and all intervening dates are present.
    # Compare the common suffix independently of dictionary-based matching.
    width = min(left,right)
    require(len(shared) == width, "No missing physical innovation dates")
    fast = np.all(np.asarray(x)[:,None,-width:]==np.asarray(y)[None,:,-width:],axis=2)
    require(np.array_equal(good,fast), "Independent overlapping-history mask")
    return good


def minimum(delta, allowed):
    chosen = abs(delta[allowed])
    # The min/max test takes both quantities at the same witness.
    return np.array([chosen[:,idx].max(1).min() for idx in GROUPS.values()])


def sensitivity(docs, first):
    result = {}
    for day in first:
        a, b = docs[day],docs[month(day,1)]
        cut=b["base"]
        stages = [(cut,a["trace"][cut],b["trace"][cut]), (day,a["trace"][day],b["trace"][day])]
        state = {}
        for end,(x,xc),(y,yc) in stages:
            same(a["root_q0"],b["root_q0"])
            measures = convert_pair(x,y,a["root_q0"],a["root"][0],b["root"][0])
            eligible = np.ones(measures[0].shape[:2],dtype=bool)
            masks = {"early":eligible} if end==cut else {"score_unrestricted":eligible,
                "score":checked_mask(a["base"],b["base"],end,xc,yc)}
            for mode, mask in masks.items():
                state[mode] = {key: minimum(delta,mask).tolist()
                               for key,delta in zip(("main",*SCALES),measures,strict=True)}
        result[day] = state
    return result


def canonical(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,
                             separators=(",", ":"),allow_nan=False).encode("utf8")).hexdigest()


def old_receipt(lab, plan):
    stamps=plan["legacy"]
    root=lab/"结构续验_20261230"
    hits=[p for p in root.glob("*/签收.json") if p.resolve().is_relative_to(root.resolve())
          and digest(p)==stamps["receipt"]]
    require(len(hits)==1,"Unique earlier signed measurement")
    file=hits[0]
    require(digest(file.parent/"登记.md")==stamps["design"]
            and digest(file.parent/"check.py")==stamps["script"],"Unmodified original design and checker")
    return read(file)


def summarize(detail, alt):
    raw=summary(detail)
    base={}
    flips={}
    for mode in MODES:
        d=raw[mode]
        base[mode]={"pairs":d["pairs"]}
        for type_ in ("fields","joint"):
            base[mode][type_] = {k:[v[0],v[1],round(v[2]*100,6),round(v[3]*100,6)]
                                for k,v in d[type_].items()}
        main=np.array([r[mode]["main"] for r in alt.values()])
        original = np.array([[r[mode]["joint"][g]["minimum"] for g in GROUPS] for r in detail.values()])
        same(main,original)
        for s in SCALES:
            shifted=np.array([r[mode][s] for r in alt.values()])
            old=main>.01
            new=shifted>.01
            flips[f"{mode}/{s}"] = {
                k:[int(before.sum()),int(after.sum()),int((before&~after).sum()),int((~before&after).sum())]
                for k,before,after in zip(GROUPS,old.T,new.T,strict=True)
            }
    slice_=detail["2026-02"]
    require(slice_["old_to_reopen_steps"]==0 and slice_["shared"]==["2026-01","2026-02"]
            and all(x==0 for x in slice_["early"]["minimum"]),"Equal-root registered case")
    require(alt["2026-02"]["score"]["main"]==alt["2026-02"]["score"]["common_new_denominator"]
            ==alt["2026-02"]["score"]["different_conversion"],"Same reported opening controls units")
    cuts={}
    for m in ("scored","through_root"):
        part = [v for d,v in detail.items()
                if not any((d if m=="scored" else v["old_survey"])<=t<=v["next"] for t in EXPANSIONS)]
        cuts[m]=[len(part),*(sum(v[k]["joint"]["observed_scope"]["minimum"]>.01 for v in part)
                            for k in ("score_unrestricted","score"))]
    return dict(main=base,changes=flips,clock=raw["clock"],
                early_steps={str(k):v for k,v in raw["steps"].items()},cuts=cuts,
                same_root={"windows":1,"shared_months":2,"physical_opening_equal":True,
                           "joint_exceeds":slice_["score"]["joint"]["observed_scope"]["minimum"]>.01,
                           "reset_output_down":slice_["score"]["bounds"][0][1]<0,
                           "reset_stock_up":slice_["score"]["bounds"][1][0]>0})


def stamp():
    spec=read(REG)
    require(spec["id"]==912 and set(spec["legacy"])=={"design","script","receipt"},"Registered reset audit")
    return canonical(fingerprints(FILES))


def compute(lab):
    lab=lab.resolve(strict=True)
    require(not lab.is_relative_to(ROOT), "Authorized data outside the research tree")
    code=stamp()
    plan=read(REG)
    prior=old_receipt(lab,plan)
    a,b=[edition(lab,e) for e in "AB"]
    require(a[0]==b[0]==prior["full"] and a[2]==b[2] and [a[1],b[1]]==prior["proof"],
            "Original A/B evidence preserved; independent sensitivity agrees")
    require(code==stamp(),"No edits to registered source while reading")
    agg=summarize(a[0],a[2])
    return dict(id=912,code=code,prior=plan["legacy"]["receipt"],editions=2,
                model_solves=0,aggregate=agg,aggregate_sha256=canonical(agg),private=canonical(a[2]))


def verify(report):
    require(set(report)=={"id","code","prior","editions","model_solves","aggregate","aggregate_sha256","private"}
            and report["id"]==912 and report["code"]==stamp() and report["editions"]==2
            and report["prior"]==read(REG)["legacy"]["receipt"] and report["model_solves"]==0
            and len(bytes.fromhex(report["private"]))==32,"Registered dual archive audit")
    q=report["aggregate"]
    require(report["aggregate_sha256"]==canonical(q) and set(q)==
            {"main","changes","clock","early_steps","cuts","same_root"},"Signed aggregate")
    require(set(q["main"])==set(MODES) and set(q["changes"])=={f"{m}/{s}" for m in MODES for s in SCALES}
            and q["early_steps"]=={"0":1,"1":18,"2":1} and q["clock"]=={"output":20,"stock":20,"adjacent_stock":3}
            and q["cuts"]=={"scored":[16,9,16],"through_root":[15,8,15]},"Original date and sample checks")
    for mode,n,joint in zip(MODES,(1728,17408,1728),(17,12,20),strict=True):
        part=q["main"][mode]
        require(set(part)=={"pairs","fields","joint"} and part["pairs"]==n and set(part["fields"])==set(NAMES)
                and set(part["joint"])==set(GROUPS) and part["joint"]["observed_scope"][1]==joint,
                "Coverage and common-unit thresholds")
        for a in (*part["fields"].values(),*part["joint"].values()):
            require(len(a)==4 and all(type(c) is int for c in a[:2]) and 0<=a[1]<=a[0]<=20
                    and 0<=a[2]<=a[3], "Valid ordered monthly summary")
        for alt in SCALES:
            row=q["changes"][f"{mode}/{alt}"]
            require(set(row)==set(GROUPS), "Each scaling case covers all state groups")
            for group,(before,after,down,up) in row.items():
                require(all(type(k) is int for k in (before,after,down,up)) and
                        before==part["joint"][group][1] and after==before-down+up
                        and 0<=down<=before and 0<=up<=20-before,
                        "No collapsed tightening and loosening flips")
    require(q["same_root"]==dict(windows=1,shared_months=2,physical_opening_equal=True,joint_exceeds=True,
                                reset_output_down=True,reset_stock_up=True),"Equal-root quantity control")
    return {mode:q["main"][mode]["joint"]["observed_scope"][1] for mode in MODES}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lab",type=Path)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    require(args.lab is not None or not args.publish,"Publication requires both local editions")
    value=compute(args.lab) if args.lab else read(PUBLIC)
    counts=verify(value)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,value)
    elif args.lab and PUBLIC.exists():
        require(value==read(PUBLIC),"Signed public receipt is immutable")
    print("Validated #912",counts)


if __name__=="__main__":
    main()

