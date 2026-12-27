"""#613. Move the terminal condition one layer out for a fixed set of dates."""
import argparse
import time
from pathlib import Path
import numpy as np
from . import dispatch_market605 as market
from .record import ROOT, digest, fingerprints, private_directory, read, require, write_json

solver, model = market.solver, market.model
REG = ROOT/'references/lc_evidence_dispatch_depth_20261227.json'
P = read(REG)
FILES = [*market.FILES, REG, Path(__file__).resolve()]


def selected(coverage, early):
    require(set(coverage)==set(early) and sum(early.values())==6 and len(coverage)==22
            and all(np.isfinite(v) and v>0. for v in coverage.values()),'Complete date screen')
    largest = max(sorted(coverage),key=coverage.get)
    return sorted({largest}|{d for d,flag in early.items() if flag})


def snapshot(t,x,v,key):
    """Equal weights within a signed starting pair, never mix parents."""
    j = key['layer']
    levels = {}
    for i in (j-1,j):
        z = t.allocation(x[i], v[i])
        levels[i] = market.levels(z,model.observed(t.m,z))
    delta, = market.market.transitions(levels,j,1)
    require(delta.shape==(8**j,4),'One selected dynamic transition')
    minimum = min(float(np.min(t.m.positive_anchor[18]*np.exp(a[:,18])/t.m.pref))
                  for a in v[:-1])
    require(np.isfinite(minimum) and minimum>0.,'Finite shadow coordinate')
    return dict(mean=delta.mean(0).tolist(),min_shadow_slack=minimum)


def read_tree(file, sha):
    require(digest(file)==sha, 'Signed depth-five solution')
    with np.load(file,allow_pickle=False) as f:
        require(len(f.files)==12 and set(f.files)=={k+str(i) for k in 'xv' for i in range(6)},
                'Exactly six layers')
        arrays = tuple([f[k+str(i)] for i in range(6)] for k in 'xv')
    for data,n in zip(arrays,(27,32),strict=True):
        require(all(a.shape==(8**i,n) and a.dtype==np.float64 and np.isfinite(a).all()
                    for i,a in enumerate(data)), 'Exact finite layer layout')
    return arrays


def audit(t,X,V,key):
    checks = solver.screen.verify(t,X,V,key)
    require([r['sign'] for r in checks]==[key['sign'],key['sign']-1] and
            all(r['branches']==74896 for r in checks), 'Dynamic depth five, two signs')
    return dict(passed=all(r['passed'] for r in checks),checks=checks,
                delayed=snapshot(t,X,V,key) if all(r['passed'] for r in checks) else None)


def execute(t,folder,key,original,seed,info):
    require(len(original)==len(seed)==5, 'Warm start must be depth four')
    private_directory(folder)
    t.s = original[0][0].copy()
    t.trace = []
    start = time.monotonic()
    row = dict(info,passed=False)
    try:
        with np.errstate(all='raise',under='ignore'),solver.speed.accelerated(t) as counts:
            X,V = t.correct(5,[v.copy() for v in seed])
        require(len(X)==len(V)==6, 'Depth five only')
        row.update(sha=solver.save(folder/'candidate.npz',X,V),blocks=counts)
    except solver.EXCEPTIONS as exc:
        row.update(error=type(exc).__name__,detail=str(exc)[:220])
    if 'sha' in row:
        row.update(audit(t,X,V,key))
    row.update(trace=t.trace,seconds=time.monotonic()-start)
    write_json(folder/'audit.json',row)


def inspect(t,folder,key,info,verify):
    row = read(folder/'audit.json')
    require(info=={k:row[k] for k in info} and type(row['passed']) is bool,'Signed warm start')
    if 'error' in row:
        require(not row['passed'] and 'checks' not in row and 'sha' not in row,'Failure retained')
        market.receipts._members(folder,files=['audit.json'])
        return False
    market.receipts._members(folder,files=['audit.json','candidate.npz'])
    X,V = read_tree(folder/'candidate.npz',row['sha'])
    checks = row['checks']
    require([z['sign'] for z in checks]==[key['sign'],key['sign']-1] and
            all(c['branches']==74896 for c in checks) and
            checks[0]['limit']==row['trace'][-1]['limit'] and
            row['passed']==all(z['passed'] for z in checks)==(row['delayed'] is not None),
            'Signed acceptance with fixed depth and no substitution')
    if verify:
        again = audit(t,X,V,key)
        require(again=={k:row[k] for k in again},'Independent archive-B replay')
    return row['passed']


def run(base,root,dest,arm,pair,action):
    require(arm in P['arms'] and pair in range(8) and action in ('run','verify') and
            not any(dest.resolve().is_relative_to(p.resolve()) for p in (ROOT,base,root)),
            'Registered batch and private destination')
    verify,rule = action=='verify',P['rule']
    stamp = fingerprints(FILES)
    t,inputs,origin = solver.prepare(base,rule,'B' if verify else 'A')
    cover = {d:inputs(d,0)[0]['cover'] for d in market.DATES}
    days = selected(cover,market.timing.private_flags(base.parent))
    require(min(cover,key=cover.get) in days and len(days)==P['targets']==7 and
            sum(inputs(d,0)[0]['layer']==2 for d in days)==1,
            'Registered conservative, high and low stock months')
    history = market.receipts.lane(root,arm,rule,pair%4,origin) if arm=='both' else None
    folder = dest/arm/f'pair{pair}'
    require(folder.resolve()==dest.resolve()/arm/f'pair{pair}', 'Private directory boundary')
    header = dict(id=613,arm=arm,pair=pair,origin=origin,sha256_lf=stamp)
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'No mixed source code')
    entries = []
    for position,d in enumerate(days):
        key,x,v,sha = inputs(d,pair)
        raw = x[0][0].copy()
        require(key['cover']==cover[d],'Same starting inventory for every opening sign')
        if history is not None:
            p = root/arm/rule/f'lane{pair%4}'/d/f'pair{pair}'
            require(digest(p/'audit.json')==history[d,pair],'Intact four-level warm start')
            signed,sol = solver.replay(t,p,arm,key,sha,False)
            require(signed['passed'] and sol is not None, 'No substitution for failed parent')
            x,v = sol
            sha = history[d,pair]
        target = folder/d
        require(target.resolve()==folder.resolve()/d, 'Dedicated attempt directory')
        with model.installed(t,arm):
            np.testing.assert_allclose(x[0][0],model.opening(t.m,raw),atol=1.e-11,rtol=0.)
            info = dict(day=d,sign=key['sign'],source=sha,layer=key['layer'],warm=snapshot(t,x,v,key))
            if not verify and not (target/'audit.json').is_file():
                execute(t,target,key,x,v,info)
            ok = inspect(t,target,key,info,verify)
        entries.append(dict(day=d,passed=ok,sha=digest(target/'audit.json')))
        print('record',action,arm,rule,pair,position,pair,ok,flush=True)
    require(fingerprints(FILES)==stamp,'Stable code')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',dict(header,entries=entries))
    cert = solver.certify(folder,header,entries)
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',cert)
        require(read(folder/'review.json')==cert,'Identical replay')
    print('complete',action,arm,rule,pair,cert['passed'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for option in ('base','root','dest'):
        cli.add_argument('--'+option,type=Path,required=True)
    cli.add_argument('--arm',choices=P['arms'],required=True)
    cli.add_argument('--pair',type=int,choices=range(8),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(cli.parse_args()))
