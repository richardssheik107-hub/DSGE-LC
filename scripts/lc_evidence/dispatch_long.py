"""#619. Hold one signed d5 root fixed and roll each of its successors out to d5."""
import argparse
from pathlib import Path
import time
import numpy as np

from . import dispatch_roll as roll, dispatch_long_guard as guard
from .record import ROOT, digest, read, require, write_json, private_directory, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_long_20261227.json'
P = read(REG)
FILES = [*roll.FILES,REG,Path(guard.__file__).resolve(),Path(__file__).resolve()]


def step(t,folder,k,initial,controls):
    private_directory(folder)
    t.s=initial.copy()
    t.trace=[]
    start=time.monotonic()
    trial=dict(child=k)
    warm = roll.layout.split(controls,k)
    try:
        with np.errstate(all='raise',under='ignore'),roll.solver.speed.accelerated(t) as count:
            x,v=t.correct(5,warm)
    except roll.solver.EXCEPTIONS as exc:
        trial.update(error=type(exc).__name__,detail=str(exc)[:220])
    else:
        np.testing.assert_array_equal(x[0][0],initial)
        trial.update(sha=roll.solver.save(folder/'tree.npz',x,v),blocks=count)
    trial.update(trace=t.trace,seconds=time.monotonic()-start)
    write_json(folder/'result.json',trial)


def renew(t,folder,x,v,key,verify):
    t.s=x[0][0].copy()
    original=roll.root_audit.roots(t,x,v,key)
    require(all(z['passed'] for z in original),'Signed d5 control must still pass')
    attempts,actions=[],[]
    for k in range(8):
        target=folder/f'child{k}'
        require(target.resolve()==folder.resolve()/f'child{k}', 'Stable private worker directory')
        if not verify and not (target/'result.json').is_file():
            step(t,target,k,x[1][k],v)
        trial=read(target/'result.json')
        require(trial['child']==k and ('sha' in trial)!=('error' in trial),'Complete trial')
        saved='sha' in trial
        roll.market.receipts._members(target,files=['result.json']+(['tree.npz'] if saved else []))
        case=dict(child=k,sha=digest(target/'result.json'),saved=saved,passed=False)
        if saved:
            cx,cv=roll.depth.read_tree(target/'tree.npz',trial['sha'])
            np.testing.assert_array_equal(cx[0][0],x[1][k])
            t.s=x[1][k].copy()
            require(t.measure(cx,cv)['limit']==trial['trace'][-1]['limit'],'Trace agrees with the child')
            checks=guard.child(t,cx,cv,x[1][k],key['sign'])
            require([z['sign'] for z in checks]==[key['sign'],key['sign']-1] and
                    all(z['branches']==74896 for z in checks),'Every parent sign and leaf')
            case.update(checks=checks,passed=all(z['passed'] for z in checks))
            if case['passed']:
                actions.append(cv[0].copy())
            del cx,cv
        attempts.append(case)
        print('child',k,case['passed'],flush=True)
    result=dict(five=original,children=attempts,stage='child_rejected')
    if len(actions)==8:
        # roots() reads only the two initial layers. Use the signed parent and
        # its exact first-level states. Only the first-level decision is renewed.
        updated=[v[0],np.vstack(actions),*v[2:]]
        t.s=x[0][0].copy()
        renewed=roll.root_audit.roots(t,x,updated,key)
        require([a['sign'] for a in renewed]==[key['sign'],key['sign']-1],'Both openings')
        result.update(renewed=renewed,
                      stage='consistent' if all(z['passed'] for z in renewed) else 'root_rejected')
    return result


def run(base,root,dest,arm,position,action):
    require(arm in P['arms'] and position in range(7) and P['pair']==0 and
            not any(dest.resolve().is_relative_to(p.resolve()) for p in
                    (ROOT,base,root/'runs613full',root/'runs607',root/'runs618')),
            'Declared scope in separate private storage')
    verify=action=='verify'
    folder=dest/arm/f'position{position}'
    require(folder.resolve()==dest.resolve()/arm/f'position{position}', 'Private folder')
    stamp=fingerprints(FILES)
    t,source,days,origin=roll.obtain(base,root,arm,0,'B' if verify else 'A')
    key,_,_,long,seals=source(position)
    require(key['day']==days[position] and key['sign']==1 and len(days)==7,'One signed target')
    header=dict(id=619,arm=arm,position=position,origin=origin,seals=seals,sha256_lf=stamp)
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'No mixed continuation')
    record=dict(stage='unresolved_parent')
    if long is not None:
        with roll.depth.model.installed(t,arm):
            record=renew(t,folder,*long,key,verify)
    require(fingerprints(FILES)==stamp,'Stable code')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',dict(header,record=record))
    require(read(folder/'index.json')==dict(header,record=record),'Signed roll result')
    if verify:
        review=dict(index=digest(folder/'index.json'),edition='B',stage=record['stage'])
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',review)
        require(read(folder/'review.json')==review,'Replay stable')
    print('record',action,arm,P['rule'],0,position,0,record['stage'],flush=True)
    print('complete',action,arm,position,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('root','base','dest'):
        cli.add_argument('--'+key,required=True,type=Path)
    cli.add_argument('--arm',choices=P['arms'],required=True)
    cli.add_argument('--position',choices=range(7),type=int,required=True)
    cli.add_argument('--action',choices=['run','verify'],required=True)
    run(**vars(cli.parse_args()))
