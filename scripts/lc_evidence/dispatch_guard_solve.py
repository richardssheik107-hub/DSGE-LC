"""#611. Registered seller floor on signed #571 and #607 trees."""
import argparse
from datetime import datetime
from pathlib import Path
import time
import numpy as np

from . import (dispatch_guard as guard, dispatch_guard_verify as audit,
               dispatch_receipts as seals, dispatch_solve605 as base_solver)
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, write_json

FILES = list(dict.fromkeys([*audit.FILES,*base_solver.FILES,Path(seals.__file__).resolve(),
                           Path(__file__).resolve()]))
PLAN = guard.PLAN
SOURCE = base_solver.PLAN


def source(base,root,rule,arm,edition,lane):
    t,inputs,origin = base_solver.prepare(base,rule,edition)
    kind = PLAN['arms'][arm][0]
    refs = None
    if kind=='both':
        refs = seals.lane(root,kind,rule,lane,origin)
        # Do not turn an incomplete predecessor into a full policy.
        require(all(read(root/kind/rule/f'lane{i}'/'review.json')['passed']==44 for i in range(4)),
                'Predecessor must be complete')
    def witness(d,k):
        key,x,v,sha = inputs(d,k)
        if refs is not None:
            p = root/kind/rule/f'lane{lane}'/d/f'pair{k}'
            require(refs[d,k]==digest(p/'audit.json'), 'Audited #607 reference')
            r,solution = base_solver.replay(t,p,kind,key,sha,False)
            require(r['passed'] and solution is not None,'Same fully solved tree')
            x,v = solution
            sha = refs[d,k]
        return key,x,v,sha
    return t,witness,origin


def attempt(t,p,arm,key,x,v,sha):
    private_directory(p)
    record = dict(arm=arm,source=sha,steps=[],passed=False)
    seed = v
    for label,fraction in base_solver.STEPS:
        step = dict(label=label)
        record['steps'].append(step)
        started = time.monotonic()
        with guard.installed(t,arm,fraction):
            t.s = x[0][0].copy()
            require(t.s[18]>=guard.cover(t.m,t.s[19]),'Incompatible opening stock')
            t.trace = []
            try:
                with np.errstate(all='raise',under='ignore'),guard.accelerated(t) as counts:
                    X,V = t.correct(4,[a.copy() for a in seed])
            except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as err:
                step.update(trace=t.trace,error=type(err).__name__,detail=str(err)[:220])
                if label=='direct':
                    continue
                break
            inherited = (label=='direct' and all(np.array_equal(a,b) for a,b in zip(v,V,strict=True)))
            if inherited:
                for a,b in zip(X,x,strict=True):
                    np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0.)
            step.update(trace=t.trace,blocks=counts,seconds=time.monotonic()-started,
                        inherited=inherited,sha=sha if inherited else base_solver.save(p/(label+'.npz'),X,V))
            checks = audit.verify(t,X,V,key,fraction)
            step['checks'] = checks
            ok = all(c['passed'] for c in checks)
            if fraction==1. and ok:
                record['passed'] = True
                break
            if fraction<1. and ok:
                seed = V
                continue
            if fraction<1. or max(a['limit'] for a in checks)<=audit.ck.threshold('raw'):
                break
    write_json(p/'audit.json',record)


def replay(t,p,arm,key,x,v,sha,verify):
    r = read(p/'audit.json')
    require(r['arm']==arm and r['source']==sha and type(r['passed']) is bool and 1<=len(r['steps'])<=3,
            'Original seller experiment source')
    accepted = None
    files = {'audit.json'}
    for idx,step in enumerate(r['steps']):
        tag,fraction = base_solver.STEPS[idx]
        require(step['label']==tag,'Registered trials only')
        more = idx+1<len(r['steps'])
        if 'error' in step:
            seals._error(step)
            require(more==(idx==0) and 'sha' not in step and 'checks' not in step,
                    'Exception remains unverified')
            continue
        checks = step['checks']
        seals._trace(step['trace'])
        if step['inherited']:
            require(idx==0 and step['sha']==sha and len(step['trace'])==1,'Rechecked old witness')
            X,V = x,v
        else:
            name = tag+'.npz'
            files.add(name)
            X,V = base_solver.load(p/name,step['sha'])
        require([a['sign'] for a in checks]==[key['sign'],key['sign']-1]
                and checks[0]['limit']==step['trace'][-1]['limit']
                and all(a['branches']==9360 and a['fraction']==fraction for a in checks),
                'Complete correct replay for both initial signs')
        if verify:
            with guard.installed(t,arm,fraction):
                require(audit.verify(t,X,V,key,fraction)==checks,'New process and second archive agree')
        ok = all(a['passed'] for a in checks)
        require(more==((idx==0 and max(a['limit'] for a in checks)>audit.ck.threshold('raw'))
                       or (idx==1 and ok)), 'Only retry numerical failures')
        if fraction==1. and ok:
            accepted = X,V
    require(r['passed']==(accepted is not None),'One decision for every opening')
    seals._members(p,files=files)
    return r,accepted


def evaluate(base,root,dest,rule,arm,lane,action):
    require(not dest.resolve().is_relative_to(ROOT) and not dest.resolve().is_relative_to(root.resolve())
            and not dest.resolve().is_relative_to(base.resolve()),'New separate private folder')
    verify = action=='verify'
    edition = 'B' if verify else 'A'
    folder = dest/arm/rule/f'lane{lane}'
    t,get,origin = source(base,root,rule,arm,edition,lane)
    header = dict(id=611,arm=arm,rule=rule,lane=lane,origin=origin,sha256_lf=fingerprints(FILES))
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'No mixed source versions')
    items = []
    for d,k in base_solver.lag.pairs(lane):
        p = folder/d/f'pair{k}'
        key,x,v,sha = get(d,k)
        if not verify and not (p/'audit.json').is_file():
            attempt(t,p,arm,key,x,v,sha)
        r,_ = replay(t,p,arm,key,x,v,sha,verify)
        items.append(dict(day=d,pair=k,sha=digest(p/'audit.json'),passed=r['passed']))
        print('record',action,arm,rule,lane,d,k,r['passed'],len(r['steps']),
              datetime.now().isoformat(),flush=True)
    check_hashes(header,FILES)
    require(len(items)==44,'Every pair retained')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',dict(header,entries=items))
    review = base_solver.certify(folder,header,items)
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',review)
        require(read(folder/'review.json')==review,'Independent reconstruction')
    print('complete',action,arm,rule,lane,review['passed'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','root','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--rule',choices=PLAN['rules'],required=True)
    cli.add_argument('--arm',choices=PLAN['arms'],required=True)
    cli.add_argument('--lane',type=int,choices=range(4),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    evaluate(**vars(cli.parse_args()))
