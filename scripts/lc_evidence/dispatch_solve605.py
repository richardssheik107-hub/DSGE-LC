"""#607. Re-solve the paired historical trees, then replay a separate archive.

All private attempts have unique folders. A resume only continues an interrupted
batch at a new pair. No target-month outcome is an argument to the solver.
"""
import argparse
from datetime import datetime
from pathlib import Path
import time
import numpy as np

from . import (dispatch_model as model, dispatch_screen as screen, delivery_lag_report as old,
               delivery_leaf_check as speed)
from .record import ROOT, digest, fingerprints, private_directory, read, require, write_json

lag = model.lag
PLAN = model.PLAN
FILES = list(dict.fromkeys([*screen.FILES,*speed.FILES,*old.FILES,Path(__file__).resolve()]))
STEPS = (('direct',1.),('half',.5),('retry',1.))
EXCEPTIONS = (ArithmeticError, RuntimeWarning, ValueError, AssertionError, np.linalg.LinAlgError)


def prepare(base,rule,edition):
    require(rule in PLAN['rules'] and edition in ('A','B'), 'Fixed rule and archive')
    ix, mode = int(rule[1]),rule[3:]
    t, source, stamp, news, terms = lag.prepare(base,ix,mode,edition)
    origin = base/'前期载荷571'
    sealed, receipts = old.attest(origin,ix,mode,stamp)
    require(all(s['passed'] for s in sealed.values()), 'All reference trees certified')
    def inputs(d,k):
        key, _, _ = source(d,k)
        p = lag.prev.path(origin,ix,mode,k%lag.LANES)/d/f'pair{k}'
        sha = digest(p/'audit.json')
        require(sealed[d,k]['receipt']==sha, 'Authentic #571 receipt')
        record,(x,v) = lag.prev.load(t,p,key)
        require(record['passed'] and key['day']==d and key['sign']==2*k+1 and
                key['layer'] in (1,2), 'Reference day and opening sign')
        return key,x,v,sha
    return t,inputs,receipts


def save(p,X,V):
    with p.open('xb') as fh:
        np.savez_compressed(fh, **{s+str(j):a for s,u in [('x',X),('v',V)] for j,a in enumerate(u)})
    return digest(p)


def load(p,sha):
    require(digest(p)==sha,'Intact archived decisions')
    with np.load(p,allow_pickle=False) as f:
        require(set(f.files)=={s+str(i) for s in 'xv' for i in range(5)},'Four dynamic levels')
        return tuple([f[s+str(i)] for i in range(5)] for s in 'xv')


def attempt(t,folder,arm,key,x,v,sha):
    private_directory(folder)
    row = dict(arm=arm,source=sha,steps=[],passed=False)
    seed = v
    for label,fraction in STEPS:
        step = dict(label=label)
        row['steps'].append(step)
        started = time.monotonic()
        with model.installed(t,arm,fraction):
            t.trace = []
            try:
                t.s = model.opening(t.m,x[0][0])
                with np.errstate(all='raise',under='ignore'), speed.accelerated(t) as counts:
                    X,V = t.correct(4,[a.copy() for a in seed])
                step.update(sha=save(folder/(label+'.npz'),X,V),blocks=counts)
            except EXCEPTIONS as exc:
                step.update(error=type(exc).__name__,detail=str(exc)[:220])
            finally:
                step.update(trace=t.trace,seconds=time.monotonic()-started)
            if 'sha' in step:
                # Verification failures are never considered converged. An unexpected
                # audit exception must stop the lane so it cannot be called complete.
                checks = screen.verify(t,X,V,key,fraction)
                step['checks'] = checks
                success = all(c['passed'] for c in checks)
                if fraction==1. and success:
                    row['passed'] = True
                    break
                if fraction<1. and success:
                    seed = V
                    continue
                if (fraction<1. or max(c['limit'] for c in checks)<=screen.ck.threshold('raw')):
                    break
            elif fraction<1.:
                break
    write_json(folder/'audit.json',row)


def replay(t,folder,arm,key,sha,verify):
    row = read(folder/'audit.json')
    steps = row['steps']
    require(row['arm']==arm and row['source']==sha and type(row['passed']) is bool and
            1<=len(steps)<=3,'Fixed arm and source')
    solution = None
    for i,step in enumerate(steps):
        label,fraction = STEPS[i]
        path = folder/(label+'.npz')
        require(step['label']==label and ('sha' in step)==path.is_file()
                and ('error' in step)!=('checks' in step) and ('checks' in step)==('sha' in step),
                'One classified step with unique output')
        more = i+1<len(steps)
        if 'error' in step:
            require(more==(i==0),'Only a failed direct step can lead to a half-step')
            continue
        checks = step['checks']
        require([a['sign'] for a in checks]==[key['sign'],key['sign']-1] and
                checks[0]['limit']==step['trace'][-1]['limit'] and
                all(a['branches']==9360 for a in checks), 'Coverage and trace')
        X,V = load(path,step['sha'])
        if verify:
            with model.installed(t,arm,fraction):
                require(screen.verify(t,X,V,key,fraction)==checks, 'Independent new process replay')
        ok = all(c['passed'] for c in checks)
        require(more==((i==0 and max(a['limit'] for a in checks)>screen.ck.threshold('raw'))
                       or (i==1 and ok)), 'Registered numerical continuation only')
        if fraction==1. and ok:
            solution = X,V
    require(row['passed']==(solution is not None),'No missing or half-step solutions')
    return row,solution


def lane_seal(arm,rule,lane,receipts):
    return dict(id=607,arm=arm,rule=rule,lane=lane,origin=receipts,sha256_lf=fingerprints(FILES))


def certify(folder,header,entries):
    given = read(folder/'index.json')
    require(given==dict(header,entries=entries),'Reference, file hashes and all ordered attempts')
    return dict(index=digest(folder/'index.json'),edition='B',passed=sum(o['passed'] for o in entries))


def run(base,dest,rule,arm,lane,action):
    require(arm in PLAN['arms'] and not dest.resolve().is_relative_to(ROOT) and
            not dest.resolve().is_relative_to(base.resolve()),'Private new directory outside baseline')
    folder = dest/arm/rule/f'lane{lane}'
    verify = action=='verify'
    t,inputs,receipts = prepare(base,rule,'B' if verify else 'A')
    header = lane_seal(arm,rule,lane,receipts)
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'No mixed code versions in this lane')
    entries = []
    for d,k in lag.pairs(lane):
        p = folder/d/f'pair{k}'
        key,x,v,sha = inputs(d,k)
        if not verify and not (p/'audit.json').exists():
            attempt(t,p,arm,key,x,v,sha)
        r,_ = replay(t,p,arm,key,sha,verify)
        entries.append(dict(day=d,pair=k,passed=r['passed'],sha=digest(p/'audit.json')))
        print('record',action,arm,rule,lane,d,k,r['passed'],len(r['steps']),datetime.now().isoformat(),
              flush=True)
    require(header==lane_seal(arm,rule,lane,receipts) and len(entries)==44,'No drift')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',dict(header,entries=entries))
    certificate = certify(folder,header,entries)
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',certificate)
        require(read(folder/'review.json')==certificate,'Same verified result')
    print('complete',action,arm,rule,lane,certificate['passed'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--rule',choices=PLAN['rules'],required=True)
    cli.add_argument('--arm',choices=PLAN['arms'],required=True)
    cli.add_argument('--lane',type=int,choices=range(4),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(cli.parse_args()))
