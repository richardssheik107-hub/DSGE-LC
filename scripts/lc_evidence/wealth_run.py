"""Reconcile the local run against the fixed designs and publish aggregate evidence only."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import buffer, domains, gestation, horizon, sample
from . import wealth_burst as burst, wealth_cross as cross, wealth_paths as paths
from .euler_precision import E35
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows)

RECEIPT = VERIFY / "lc_evidence_wealth_20261217.json"
FILES = list(dict.fromkeys([*paths.FILES,*cross.FILES,*burst.FILES,*gestation.FILES,
                            *horizon.FILES,Path(__file__).resolve()]))


def planned():
    obj = {k:0 for k in paths.KINDS}
    for k, _, _, seq in paths.jobs():
        obj[k] += len(seq)*paths.T
    obj["fixed"] = domains.verify()["parts"]["corners"]["failures"]
    obj["children"] = 16*obj["fixed"]
    return obj


def one_series(data):
    by_point = data[0]["kind"] in ("fixed", "children")
    valid = [r for r in data if not r["domain"]]
    rejected = [r for r in data if r["accepted"]=="False"]
    require(len(valid)==len(data), "Incomplete domain: inspect before reporting")
    def key(r):
        return int(r["group"]),int(r["path"])
    def low(label):
        return min(float(r[label]) for r in valid)
    def high(label):
        return max(float(r[label]) for r in valid)
    return dict(visited=len(data),failures=len(rejected),domain=len(data)-len(valid),
                histories=None if by_point else len({key(r) for r in data}),
                failed_histories=None if by_point else len({key(r) for r in rejected}),
                earliest_h=min((int(r["h"]) for r in rejected),default=None),
                by_worst=dict(Counter(r["worst"] for r in rejected)),
                by_sign=dict(Counter(str(int(r["first_sign"])) for r in rejected)),
                max_raw=high("raw_max"), max_settlement=high("settlement"),
                scalar_checks=sum(bool(r["independent"]) for r in data),
                max_scalar_gap=max((float(r["independent"]) for r in data if r["independent"]),default=None),
                max_euler={k:max(abs(float(r[k])) for r in valid) for k in E35},
                minima={k:low(k) for k in sample.MARGINS},
                range_cI_rel=[low("cI_rel"),high("cI_rel")],range_cF_rel=[low("cF_rel"),high("cF_rel")],
                min_distance=low("distance_pct_spot"), max_carry_error=high("carry_identity_error"),
                max_stock=high("I"), min_variance=low("variance"))


def verify_rows(lines, seqs, k, group, seed, old):
    by_path=defaultdict(list)
    for r in lines:
        path,h = int(r["path"]),int(r["h"])
        seq = seqs[path]
        require(r["kind"]==k and int(r["group"])==group and int(r["seed"])==seed,
                "Changed block")
        r["first_sign"] = int(seq[0])
        if k=="fixed":
            x = np.array([float(r[f"state{i}"]) for i in range(17)])
            require(np.array_equal(old[group,h],x), "Changed fixed state")
        if k=="children":
            require((group,h-1) in old and int(r["arm"])==16*(h-1)+int(r["innovation"]),
                    "Child labelling")
        else:
            require(int(r["innovation"])==seq[h],"Innovations")
        by_path[path].append((h,int(r["innovation"])))
        ok = (not r["domain"] and float(r["raw_max"])<=paths.PLAN["raw"]
              and float(r["settlement"])<=paths.PLAN["settlement"]
              and all(float(r[x])>0 for x in sample.MARGINS))
        require(ok==(r["accepted"]=="True"),"Gate mismatch")
    if k in ("fixed","children"):
        target = sorted(h for g,h in old if g==group)
        expected = ([(h,group) for h in target] if k=="fixed" else
                    [(h+1,j) for h in target for j in range(16)])
        require(by_path=={0:expected},"Missing stress states")
    else:
        require(by_path=={j:list(enumerate(seq)) for j,seq in enumerate(seqs)},"Incomplete path")


def collect(folder,history):
    idx=read(folder/"index.json")
    check_hashes(idx,paths.FILES)
    require(idx["plan"]==paths.PLAN,"Design drift")
    old=paths.prior(history)
    blocks=defaultdict(list)
    switches=[]
    totals=planned()
    tasks={f"{k}_{g:03d}":(k,g,s,d) for k,g,s,d in paths.jobs()}
    require(set(tasks)==set(idx["parts"]),"Missing tasks")
    for tag,(kind,g,seed,draws) in tasks.items():
        part=idx["parts"][tag]
        target=folder/tag
        require(part==read(target/"audit.json") and part["policy"]==idx["policy"]["weights"]
                and part["failures_sha256"]==digest(target/"failures.json"),"Input integrity")
        data=rows(target/"history.csv",part["local_sha256"]["history.csv"])
        require(sum(r["accepted"]=="False" for r in data)==len(read(target/"failures.json")),
                "Missing rejection record")
        for k in sorted({r["kind"] for r in data}):
            series=[r for r in data if r["kind"]==k]
            verify_rows(series,draws,k,g,seed,old)
            stats=one_series(series)
            require(all(stats[field]==part["stats"][k][field]
                        for field in ("max_raw","max_settlement","failures","visited","minima")),
                    "Stored summary mismatch")
            blocks[k].append(stats)
            if k in ("turn","release"):
                h=g if k=="turn" else g//10
                switches.append(dict(kind=k,prefix=h,repeat=g%10 if k=="release" else 0,
                                     paths=stats["histories"],failed=stats["failed_histories"],
                                     first_h=stats["earliest_h"],failures=stats["failures"],peak=stats["max_raw"]))
    samples={}
    for k, group in blocks.items():
        r = dict(planned=totals[k])
        for field in ("visited","failures","scalar_checks","domain","histories","failed_histories"):
            r[field]=None if group[0][field] is None else sum(x[field] for x in group)
        r["earliest_h"]=min((x["earliest_h"] for x in group if x["failures"]),default=None)
        for field in ("max_raw","max_settlement","max_carry_error","max_stock","max_scalar_gap"):
            r[field]=max((x[field] for x in group if x[field] is not None),default=None)
        for field in ("min_distance","min_variance"):
            r[field]=min(x[field] for x in group)
        for field in ("by_worst","by_sign"):
            r[field]=dict(sum((Counter(x[field]) for x in group),Counter()))
        for field in ("range_cI_rel","range_cF_rel"):
            r[field]=[min(x[field][0] for x in group),max(x[field][1] for x in group)]
        r["max_euler"]={e:max(x["max_euler"][e] for x in group) for e in E35}
        r["minima"]={e:min(x["minima"][e] for x in group) for e in sample.MARGINS}
        r["passed"]=r["visited"]==r["planned"] and r["failures"]==0
        samples[k]=r
    return idx["policy"],samples,switches


def compute(src,pol,rule,replica,validation,history,short,out):
    dest=private_directory(out)
    sig=fingerprints(FILES)
    info,samples,switches=collect(validation,history)
    require(info==read(rule/"freeze.json") and info["history"]==digest(history),"Projection")
    require(rule.resolve()!=replica.resolve() and all(
        digest(rule/file)==digest(replica/file) for file in ("weights.npy","freeze.json")),
        "Independent policy build differed")
    compare=read(short/"audit.json")
    check_hashes(compare,burst.FILES)
    require(compare["plan"]==burst.PLAN and compare["policy"]==info["weights"],"Short prefix design")
    for k,sha in compare["block_sha256"].items():
        target=short/k
        block=read(target/"audit.json")
        require(digest(target/"audit.json")==sha and digest(target/"history.csv")==block["local_sha256"]["history.csv"]
                and digest(target/"failures.json")==block["failures_sha256"], "Paired run changed")
    paired=rows(short/"paired.csv",compare["local_sha256"]["paired.csv"])
    typed=[{k:(v if k=="policy" else float(v) if k in ("peak","settlement","min_consumption")
                else int(v) if v else None) for k,v in r.items()} for r in paired]
    require(burst.compare(typed)==compare["paired"], "Paired comparison")
    g, starts=gestation.run()
    buf,tables=buffer.compute()
    print("Checking scalar calls on selected states",flush=True)
    control,points=cross.run(src,pol,rule,validation)
    table=dict(sha256_lf=sig,design=paths.PLAN,freeze=info,
               identical_policy_rebuild=True,old=domains.verify()["parts"]["corners"], samples=samples,
               original_stress_repaired=all(samples[k]["passed"] for k in ("constant","children","fixed")),
               entire_design_passed=all(v["passed"] for v in samples.values()),
               independent_upper_95=horizon.upper(samples["iid"]["histories"],
                                                  samples["iid"]["failed_histories"],.05),
               switches=switches,paired=compare["paired"],paired_plan=burst.PLAN,
               same_state=control,gestation=g,buffer=buf,
               local_index=digest(validation/"index.json"),local_short=digest(short/"audit.json"),
               replace_parent=False, global_solution=False, real_parameter_estimates=False)
    validate(table)
    return finish(dest,table,{"gestation.csv":starts,**tables,"switches.csv":switches,
                              "paired.csv":typed,"cross.csv":points})


def validate(rec):
    check_hashes(rec,FILES)
    require(rec["design"]==paths.PLAN and rec["paired_plan"]==burst.PLAN
            and rec["old"]==domains.verify()["parts"]["corners"],"Versions")
    a=rec["samples"]
    for k,n in planned().items():
        r=a[k]
        require(n==r["planned"]==r["visited"] and r["domain"]==0
                and sum(r["by_worst"].values())==sum(r["by_sign"].values())==r["failures"]
                and r["max_carry_error"]<1e-12 and r["max_stock"]==0 and r["min_variance"]>0
                and min(r["minima"].values())>0,"Coverage or slack")
        require(r["passed"]==(r["max_raw"]<=paths.PLAN["raw"]
                and r["max_settlement"]<=paths.PLAN["settlement"] and not r["failures"]),"Original gates")
    require(rec["entire_design_passed"]==all(r["passed"] for r in a.values()) and
            rec["original_stress_repaired"]==all(a[k]["passed"] for k in ("constant","fixed","children"))
            and not any(rec[k] for k in ("replace_parent","global_solution","real_parameter_estimates")),
            "Scope")
    require(rec["identical_policy_rebuild"] and rec["freeze"]["parent"]==rec["old"]["policy"]
            and rec["freeze"]["history"]==rec["old"]["local_sha256"]["history.csv"],"Parent")
    require(np.isclose(rec["independent_upper_95"],
                       horizon.upper(a["iid"]["histories"],a["iid"]["failed_histories"],.05),
                       atol=1e-14,rtol=0),
            "Path count")
    for k in ("turn","release"):
        subset=[v for v in rec["switches"] if v["kind"]==k]
        require(sum(v["failures"] for v in subset)==a[k]["failures"]==rec["same_state"]["groups"][k]["n"]
                and sum(v["failed"] for v in subset)==a[k]["failed_histories"], "Switch count")
    return rec


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    keys=("frozen","policy","rule","replica","validation","history","short","out")
    for k in keys:
        cli.add_argument("--"+k,type=Path)
    args=cli.parse_args()
    opts=[getattr(args,k) for k in keys]
    require(all(opts) or not any(opts),"All paths for local run, none for receipt only")
    r=compute(*opts) if all(opts) else validate(read(RECEIPT))
    print({k:(v["visited"],v["failures"]) for k,v in r["samples"].items()})
