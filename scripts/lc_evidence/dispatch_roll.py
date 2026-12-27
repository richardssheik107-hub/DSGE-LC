"""#618. Check rolling four-step continuation at the very same frozen opening."""
import argparse
import time
from pathlib import Path
import numpy as np
from . import (dispatch_depth as depth, dispatch_roll_layout as layout,
               dispatch_roll_root as root_audit, dispatch_roll_guard as child_audit)
from .record import ROOT, digest, read, require, fingerprints, private_directory, write_json

REG = ROOT/'references/lc_evidence_dispatch_roll_20261227.json'
PLAN = read(REG)
FILES = [*depth.FILES,REG,Path(__file__).resolve(),
         *(Path(m.__file__).resolve() for m in (layout,root_audit,child_audit))]
solver,market = depth.solver,depth.market


def obtain(base,root,arm,pair,edition):
    rule = PLAN['regime']
    require(arm in PLAN['arms']==depth.P['arms'] and rule==depth.P['rule'] and
            pair in range(8),'Registered schedule')
    t,inputs,origin = solver.prepare(base,rule,edition)
    cover = {d:inputs(d,0)[0]['cover'] for d in market.DATES}
    dates = depth.selected(cover,market.timing.private_flags(base.parent))
    require(len(dates)==7 and min(cover,key=cover.get) in dates and
            sum(inputs(d,0)[0]['layer']==2 for d in dates)==1,'Fixed starting set')
    signed = root/'runs613full'/arm/f'pair{pair}'
    parent = root/'runs607'
    ref = market.receipts.lane(parent,arm,rule,pair%4,origin) if arm=='both' else {}
    header = dict(id=613,arm=arm,pair=pair,origin=origin,sha256_lf=fingerprints(depth.FILES))
    require(read(signed/'registration.json')==header,'Same depth-five program')
    entries = [dict(day=d,passed=read(signed/d/'audit.json')['passed'],
                    sha=digest(signed/d/'audit.json')) for d in dates]
    require(read(signed/'review.json')==solver.certify(signed,header,entries),
            'Only reviewed five-step inputs')
    def source(position):
        item = entries[position]
        d = item['day']
        key,x,v,sha = inputs(d,pair)
        month,j = market.market.opening(d)
        require((key['month'],key['layer'],key['cover'],key['sign'])==(month,j-1,cover[d],2*pair+1),
                'Same announcement, target and initial sign')
        original = x[0][0].copy()
        if ref:
            path = parent/arm/rule/f'lane{pair%4}'/d/f'pair{pair}'
            require(digest(path/'audit.json')==ref[d,pair],'Intact #607 inputs')
            _,solution = solver.replay(t,path,arm,key,sha,False)
            require(solution is not None,'Four-step control present')
            x,v = solution
            sha = ref[d,pair]
        with depth.model.installed(t,arm):
            np.testing.assert_allclose(x[0][0],depth.model.opening(t.m,original),atol=1.e-11,rtol=0.)
            info = dict(day=d,sign=key['sign'],source=sha,layer=key['layer'],warm=depth.snapshot(t,x,v,key))
            ok = depth.inspect(t,signed/d,key,info,False)
        require(digest(signed/d/'audit.json')==item['sha'] and ok==item['passed'],'Warm start receipt')
        long = None
        if ok:
            report = read(signed/d/'audit.json')
            long = depth.read_tree(signed/d/'candidate.npz',report['sha'])
            np.testing.assert_array_equal(long[0][0],x[0])
        return key,x,v,long,dict(four=sha,five=item['sha'])
    return t,source,dates,digest(signed/'review.json')


def solve_child(t,target,initial,v5,k):
    private_directory(target)
    t.s = initial.copy()
    t.trace = []
    start = time.monotonic()
    trial = dict(child=k)
    seed = layout.split(v5,k)
    try:
        with np.errstate(all='raise',under='ignore'),solver.speed.accelerated(t) as count:
            x,v = t.correct(4,seed)
    except solver.EXCEPTIONS as exc:
        trial.update(error=type(exc).__name__,detail=str(exc)[:220])
    else:
        np.testing.assert_array_equal(x[0][0],initial)
        trial.update(sha=solver.save(target/'tree.npz',x,v),blocks=count)
    trial.update(trace=t.trace,seconds=time.monotonic()-start)
    write_json(target/'result.json',trial)


def node(t,case,key,x,v,long,seals,verify):
    record = dict(source=seals,complete=False,stage='unresolved_parent',children=[])
    if long is None:
        return record
    t.s = x[0][0].copy()
    record['four'] = root_audit.roots(t,x,v,key)
    record['five'] = root_audit.roots(t,*long,key)
    require(all([r['sign'] for r in record[q]]==[key['sign'],key['sign']-1] for q in
                ('four','five')), 'Two positive-control signs')
    require(all(z['passed'] for z in record['four']+record['five']), 'Both positive controls')
    children = []
    for k in range(8):
        target = case/f'child{k}'
        require(target.resolve()==case.resolve()/f'child{k}', 'Private child folder')
        if not verify and not (target/'result.json').exists():
            solve_child(t,target,x[1][k],long[1],k)
        trial = read(target/'result.json')
        require(trial['child']==k and ('sha' in trial)!=('error' in trial),'Unique child verdict')
        has_tree = 'sha' in trial
        market.receipts._members(target,files=['result.json']+(['tree.npz'] if has_tree else []))
        record['children'].append(dict(child=k,sha=digest(target/'result.json'),saved=has_tree))
        if has_tree:
            xc,vc = solver.load(target/'tree.npz',trial['sha'])
            np.testing.assert_array_equal(xc[0][0],x[1][k])
            t.s = xc[0][0].copy()
            require(t.measure(xc,vc)['limit']==trial['trace'][-1]['limit'],'Child control trace')
            children.append((xc,vc))
    if len(children)!=8:
        record['stage']='child_exception'
        return record
    X,V = layout.join(x,v,children)
    np.testing.assert_array_equal(V[0],v[0])
    np.testing.assert_array_equal(X[1],x[1])
    t.s = x[0][0].copy()
    check = child_audit.future(t,X,V,key)
    require([o['sign'] for o in check]==[key['sign'],key['sign']-1] and
            all(o['branches']==74880 for o in check),'All non-root dynamic branches')
    record.update(future=check,stage='child_rejected')
    if not all(o['passed'] for o in check):
        return record
    t.s = x[0][0].copy()
    renewed = root_audit.roots(t,X,V,key)
    require([a['sign'] for a in renewed]==[key['sign'],key['sign']-1],'Both initial signs renewed')
    ok = all(z['passed'] for z in renewed)
    record.update(renewed=renewed,complete=True,stage='consistent' if ok else 'root_rejected')
    return record


def run(base,root,dest,arm,pair,action):
    verify = action=='verify'
    require(not any(dest.resolve().is_relative_to(p.resolve()) for p in
            (ROOT,base,root/'runs613full',root/'runs607')),'Private new output separate from inputs')
    stamp = fingerprints(FILES)
    t,source,dates,origin = obtain(base,root,arm,pair,'B' if verify else 'A')
    folder = dest/arm/f'pair{pair}'
    require(folder.resolve()==dest.resolve()/arm/f'pair{pair}', 'Private run folder')
    header = dict(id=618,arm=arm,pair=pair,origin=origin,sha256_lf=stamp)
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'One frozen continuation procedure')
    entries = []
    for i,d in enumerate(dates):
        key,x,v,long,seals = source(i)
        case = folder/d
        require(case.resolve()==folder.resolve()/d,'Private target')
        with depth.model.installed(t,arm):
            row = node(t,case,key,x,v,long,seals,verify)
        path = case/'audit.json'
        if not verify and not path.exists():
            write_json(path,row)
        require(read(path)==row,'Independent replay of children and root')
        entries.append(dict(day=d,passed=row['stage']=='consistent',sha=digest(path)))
        print('record',action,arm,PLAN['regime'],pair,i,pair,row['stage'],flush=True)
    require(stamp==fingerprints(FILES),'No code drift')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',dict(header,entries=entries))
    review = solver.certify(folder,header,entries)
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',review)
        require(read(folder/'review.json')==review,'Both archives agree')
    print('complete',action,arm,pair,review['passed'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('base','root','dest'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--arm',choices=PLAN['arms'],required=True)
    cli.add_argument('--pair',choices=range(8),type=int,required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(cli.parse_args()))
