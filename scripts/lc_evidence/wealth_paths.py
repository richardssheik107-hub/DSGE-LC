"""Restart from the frozen projection, validate original conditions on both legs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import buffer, domains, sample
from . import wealth_projection as wp
from .euler_precision import E35
from .record import (HERE, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

SPEC = HERE/"wealth_scope.json"
PLAN = read(SPEC)
FILES = [*wp.FILES, *buffer.FILES, SPEC, HERE/"euler_precision.py", Path(__file__).resolve()]
T = PLAN["horizon"]
KINDS = ("constant", "fixed", "children", "turn", "release", "iid")
F = sample.frozen


def jobs():
    for k in range(16):
        yield "constant", k, 0, [np.full(T, k)]
    for h in PLAN["turn"]:
        yield "turn", h, 0, [np.r_[np.full(h,k),np.full(T-h,15-k)] for k in range(16)]
    rng = np.random.default_rng(PLAN["suffix_seed"])
    for h in PLAN["release"]:
        for j in range(4):
            yield "release", h*10+j, PLAN["suffix_seed"], [
                np.r_[np.full(h,k),rng.integers(16,size=T-h)] for k in range(16)]
    for i, seed in enumerate(PLAN["iid"]):
        draws = np.random.default_rng(seed).integers(16,size=(PLAN["per_seed"],T))
        for j, group in enumerate(np.array_split(draws,4)):
            yield "iid", i*4+j, seed, group


def prior(history):
    ref = domains.verify()["parts"]["corners"]
    data = rows(history,ref["local_sha256"]["history.csv"])
    points = {(int(r["innovation"]),int(r["h"])): np.array(
        [float(r[f"state{i}"]) for i in range(17)]) for r in data if r["accepted"]=="False"}
    require(len(points)==ref["failures"], "Original rejects")
    return points


def stats(group):
    rec = sample.stats(group,len(group))
    obs = [x for x in group if not x["domain"]]
    rec.update(min_distance=min(x["distance_pct_spot"] for x in obs),
               max_carry_error=max(x["carry_identity_error"] for x in obs),
               max_euler={k:max(abs(x[k]) for x in obs) for k in E35},
               min_cF_rel=min(x["cF_rel"] for x in obs),
               max_cF_rel=max(x["cF_rel"] for x in obs))
    return rec


def block(args):
    (src,pol,rule,folder,expected), job, old = args
    kind, group, seed, draws = job
    m, info = wp.load(src,pol,rule)
    require(info==expected and F.TOL==PLAN["raw"]==sample.PLAN["tolerance"]
            and PLAN["settlement"]==sample.PLAN["settlement"],"Policy or tolerances changed")
    tag = f"{kind}_{group:03d}"
    target = private_directory(folder/tag)
    data, failures = [], []

    def check(s, part, h, arm, seq, index):
        c, v, raw = sample.observe(m,s,len(data)%PLAN["check_every"]==0)
        fields = buffer.threshold(c,m.p,raw) if not v["domain"] else {}
        rec = dict(kind=part,seed=seed,group=group,path=index,arm=arm,h=h,innovation=int(seq[-1]))
        data.append({**rec,**v,**{k:raw["residuals"].get(k) for k in E35},
                     "entry_basis_pct":fields.get("entry_basis_pct"),
                     "distance_pct_spot":fields.get("distance_pct_spot"),
                     "carry_identity_error":fields.get("carry_identity_error")})
        if not v["accepted"]:
            failures.append({**rec,"innovation_history":seq.tolist(),"state":s.as_dict(),
                             "decision":c.as_dict(),"raw":raw["residuals"],
                             "domain":raw["domain_errors"],"settlement":float(v["settlement"])})
        return c, v["domain"]

    for index, seq in enumerate(draws):
        x = m.base.copy()
        x[:4] = m.eps[seq[0]]*m.p.shock_scales
        s = m.unpack_state(x)
        for h, j in enumerate(seq):
            if h:
                s = F.next_state(s,c,m.eps[j],m.p)
            c, invalid = check(s,kind,h,-1,seq[:h+1],index)
            if invalid:
                break
            if kind=="constant" and (group,h) in old:
                check(m.unpack_state(old[group,h]),"fixed",h,h,seq[:h+1],index)
                for arm, e in enumerate(m.eps):
                    child = F.next_state(s,c,e,m.p)
                    check(child,"children",h+1,16*h+arm,np.r_[seq[:h+1],arm],index)
    summary = {k:stats([r for r in data if r["kind"]==k]) for k in sorted({r["kind"] for r in data})}
    require(len(failures)==sum(r["failures"] for r in summary.values()), "Lost failures")
    write_json(target/"failures.json",failures)
    rec = dict(policy=info["weights"], failures_sha256=digest(target/"failures.json"),
               tag=tag, stats=summary, planned=len(draws)*T)
    finish(target,rec,{"history.csv":data})
    print(tag, len(data), len(failures), max(x["max_raw"] for x in summary.values()),flush=True)
    return tag, rec


def run(src,pol,rule,history,out,workers):
    folder = private_directory(out)
    hashes = fingerprints(FILES)
    _, info = wp.load(src,pol,rule)
    old = prior(history)
    shared = src,pol,rule,folder,info
    # Interleave the original long paths with other runs to balance workers.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = dict(pool.map(block, [(shared, a, old if a[0]=="constant" else {}) for a in jobs()]))
    require(hashes == fingerprints(FILES) and wp.load(src,pol,rule)[1]==info, "Inputs changed")
    write_json(folder/"index.json",dict(sha256_lf=hashes,policy=info,parts=parts,plan=PLAN))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen","policy","rule","history","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--workers",type=int,default=4)
    a=cli.parse_args()
    run(a.frozen,a.policy,a.rule,a.history,a.out,a.workers)
