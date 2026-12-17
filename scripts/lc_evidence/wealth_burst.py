"""Post-diagnostic, matched short constant prefixes followed by a common random tape."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import sample, wealth_paths as wp, wealth_projection as solver
from .record import digest, fingerprints, finish, private_directory, require, write_json

FILES = [*wp.FILES, Path(__file__).resolve()]
PLAN = dict(seed=20261217897, lengths=[1,6,12,18,24], repetitions=2, after=24,
            purpose="Additional comparison designed after seeing the long-prefix failures. "
            "All 16 directions. Same suffix across prefix lengths and both rules. "
            "Paired histories share signs. No unconditional failure probability.")
NAMES = ("parent", "candidate")


def sequences():
    tapes = np.random.default_rng(PLAN["seed"]).integers(
        16, size=(PLAN["repetitions"],16,PLAN["after"]))
    for h in PLAN["lengths"]:
        for rep, tape in enumerate(tapes):
            yield h, rep, [np.r_[np.full(h,i),a] for i,a in enumerate(tape)]


def part(task):
    src, pol, rule, dest, job, name = task
    h, rep, seqs = job
    m = solver.original(src,pol) if name=="parent" else solver.load(src,pol,rule)[0]
    target = private_directory(dest/f"{name}_{h:02}_{rep}")
    bad, data, summary = [], [], []
    for i, seq in enumerate(seqs):
        lines, fails = sample.follow(m, name, i, (PLAN["seed"],rep,i,0,seq))
        require(len(lines)==len(seq) and not any(r["domain"] for r in lines), "Path incomplete")
        data.extend(lines)
        bad.extend(fails)
        summary.append(dict(policy=name,prefix=h,repeat=rep,direction=i,
                            visited=len(lines),failures=len(fails),
                            first=min((r["h"] for r in fails),default=None),
                            peak=float(max(r["raw_max"] for r in lines)),
                            settlement=float(max(r["settlement"] for r in lines)),
                            prefix_failures=sum(r["h"]<h for r in fails),
                            min_consumption=float(min(r["cI_rel"] for r in lines))))
    write_json(target/"failures.json",bad)
    stats = sample.stats(data,len(seqs)*(h+PLAN["after"]))
    finish(target,dict(stats=stats,failures_sha256=digest(target/"failures.json")),
           {"history.csv":data})
    print(target.name,len(data),len(bad),flush=True)
    return target.name,digest(target/"audit.json"),summary


def compare(data):
    comparisons = []
    for h in PLAN["lengths"]:
        def select(name):
            return [r for r in data if r["policy"]==name and r["prefix"]==h]
        a,b = [select(name) for name in NAMES]
        keys = [(r,i) for r in range(PLAN["repetitions"]) for i in range(16)]
        line = dict(prefix=h,paths=len(keys))
        for label,group in zip(NAMES,(a,b),strict=True):
            require([(r["repeat"],r["direction"]) for r in group]==keys and
                    all(r["visited"]==h+PLAN["after"] for r in group),"Unpaired paths")
            line[label+"_failed_paths"] = sum(bool(r["failures"]) for r in group)
            line[label+"_failures"] = sum(r["failures"] for r in group)
            line[label+"_peak"] = max(r["peak"] for r in group)
            line[label+"_max_settlement"] = max(r["settlement"] for r in group)
        line["only_new_fails"] = sum(not x["failures"] and bool(y["failures"]) for x,y in zip(a,b))
        line["only_parent_fails"] = sum(not y["failures"] and bool(x["failures"]) for x,y in zip(a,b))
        comparisons.append(line)
    return comparisons


def compute(src,pol,rule,out,workers):
    target=private_directory(out)
    hashes=fingerprints(FILES)
    options=[(src,pol,rule,target,j,name) for j in sequences() for name in NAMES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items=list(pool.map(part,options))
    data=[r for key,fp,rows in items for r in rows]
    require(fingerprints(FILES)==hashes,"Changed sources")
    return finish(target,dict(sha256_lf=hashes, policy=solver.load(src,pol,rule)[1]["weights"],
                  plan=PLAN, paired=compare(data), block_sha256={k:fp for k,fp,_ in items}),
                  {"paired.csv":data})


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("frozen","policy","rule","out"):
        cli.add_argument("--"+arg,type=Path,required=True)
    cli.add_argument("--workers",type=int,default=4)
    a=cli.parse_args()
    compute(a.frozen,a.policy,a.rule,a.out,a.workers)
