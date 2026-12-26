"""#575. Keep the full #558 history. Restore worker complementarity on every level."""
import argparse
from datetime import datetime
from pathlib import Path
import time

import numpy as np
from . import delivery_memory_solve as src, delivery_worker_kkt as kkt
from . import delivery_worker_fast as fast
from .record import ROOT, read, require, digest, fingerprints, private_directory, write_json

REG = ROOT/'references/lc_evidence_delivery_worker_20261226.json'
FILES = list(dict.fromkeys([*src.FILES,*kkt.FILES,*fast.FILES,REG,Path(__file__).resolve()]))
RAW = src.verify.ck.threshold('raw')


def pairs(lane):
    require(type(lane) is int and lane in (0,1),'Paired lane')
    return [(d,k) for d in src.DAYS for k in range(lane,8,2)]


def arrays(p,h):
    require(digest(p)==h,'Same saved controls')
    with np.load(p,allow_pickle=False) as f:
        require(set(f.files)=={q+str(j) for q in 'xv' for j in range(5)},'Exact saved tree shape')
        X,V = [[f[z+str(j)] for j in range(5)] for z in 'xv']
    src.verify.informed._layout(X,V)
    return X,V


def key_for(key,prior,p):
    require(prior['key']==key and prior['steps'][0]['label']=='direct','Unaltered history and shift')
    return dict(original=digest(p/'audit.json'),day=key['day'],sign=key['sign'],
                preserved=prior['passed'],seed=(prior['steps'][-1] if prior['passed']
                                                 else prior['steps'][0]).get('artifact'))


def trial(t,x,v,update):
    for j in range(11):
        try:
            alpha = .5**j
            X,V = t.trial(x,v,update,alpha)
            step = max(float(np.max(np.abs(a[:,:24]-b[:,:24]))) for a,b in zip(V,v,strict=True))
            if not step<=1.:
                continue
            metrics = t.measure(X,V)
        except (ArithmeticError,ValueError,RuntimeWarning):
            continue
        return X,V,dict(alpha=alpha,step=step,**metrics)
    raise ValueError('No bounded Newton step')


def correct(t,init):
    # Original signed tree, including the full state transition in each trial.
    # Keep the #373 iteration and halving caps. Accept a finite bounded move at
    # a kink even when its residual rises. Only the final equations are scored.
    x,v = t.init(4,[z.copy() for z in init])
    t.trace = [dict(alpha=0.,step=0.,**t.measure(x,v))]
    with fast.accelerated(t) as counters:
        for i in range(18):
            if t.trace[-1]['limit']<=1.e-10:
                break
            x,v,q = trial(t,x,v,t.eliminate(x,v))
            t.trace.append(q)
            print('step',i,q['alpha'],q['limit'],flush=True)
    return x,v,counters


def compute(t,p,base,key,input_v,meta,original):
    private_directory(p)
    record = dict(**meta)
    t.s = src.root(t,key,1.)
    if meta['preserved']:
        require(original is not None,'Original accepted')
        X,V = original
        with kkt.installed(t):
            record.update(limit=t.measure(X,V)['limit'],artifact=meta['seed'])
    else:
        init = arrays(base/'direct.npz',meta['seed'])[1] if meta['seed'] else input_v
        t.trace = []
        with kkt.installed(t):
            try:
                with np.errstate(all='raise',under='ignore'):
                    X,V,counters = correct(t,init)
                    limit = t.measure(X,V)['limit']
            except (AssertionError,ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as err:
                record.update(failure=type(err).__name__,message=str(err)[:200])
            else:
                require(limit==t.trace[-1]['limit'],'Original iteration metric')
                record.update(limit=limit,counters=counters,artifact=src.old.a.s.deep.snapshot(p/'worker.npz',X,V))
            record.update(trace=t.trace)
    write_json(p/'audit.json',record)


def load(t,p,key,meta,original,recheck):
    a = read(p/'audit.json')
    require(all(k in a and a[k]==val for k,val in meta.items()) and
            (p/'worker.npz').is_file()==('artifact' in a and not a['preserved']),'Frozen trial status')
    if 'failure' in a:
        require(not a['preserved'] and 'artifact' not in a,'Keep failed solves')
        return a,None
    if a['preserved']:
        require(original is not None and a['artifact']==a['seed'],'Unchanged archived tree')
        X,V = original
    else:
        require(a['limit']==a['trace'][-1]['limit'],'Frozen convergence measure')
        X,V = arrays(p/'worker.npz',a['artifact'])
    t.s = src.root(t,key,1.)
    for left,right in zip(X,src.old.b.states(t,V),strict=True):
        src.old.h.cv.rr.close(left,right,1.e-11)
    if recheck:
        with kkt.installed(t):
            require(t.measure(X,V)['limit']==a['limit'],'Same projection and normalization')
    return a,(X,V)


def accepted(rec,checks):
    if 'failure' in rec:
        require(not checks,'No checks without a solution')
        return False
    require(len(checks)==2 and [v['sign'] for v in checks]==[rec['sign'],rec['sign']-1] and
            all(v['scan']['branches']==9360 for v in checks),'Independent checks of both collateral signs')
    return bool(rec['limit']<=RAW and all(z['passed'] for z in checks))


def review(t,key,rec,decision):
    from . import delivery_worker_verify as verify
    checks = []
    if decision is not None:
        X,V = decision
        checks = verify.verify(t,X,V,key['cover'],key['sign'],key['ratio'],key['delta'])
    return dict(passed=accepted(rec,checks),checks=checks)


def run(base,dest,ix,mode,lane,action,until=None,stop=None):
    folder = src.path(dest,ix,mode,lane)
    require(folder.resolve().is_relative_to(base.resolve()) and not folder.resolve().is_relative_to(ROOT)
            and (action!='run' or not folder.exists()) and read(REG)['id']==575,'Separate worker trial')
    verify = action=='verify'
    t,source,stamp,_,_ = src.prepare(base,ix,mode,'B' if verify else 'A')
    prior = src.path(base/'开盘扰动558',ix,mode,lane)
    if verify:
        from . import delivery_worker_verify as check
        checked = fingerprints(check.FILES)
    design = dict(id=575,history=stamp,sha256_lf=fingerprints(FILES),lane=lane)
    items,results = [],[]
    for d,k in pairs(lane):
        srcdir = prior/d/f'pair{k}'
        p = folder/d/f'pair{k}'
        while until and not (srcdir/'audit.json').is_file():
            require(datetime.now()<until,'Input deadline')
            time.sleep(15.)
        if until and time.time()-(srcdir/'audit.json').stat().st_mtime<2.:
            time.sleep(3.)
        key,x,v = source(d,k)
        prev,w = src.load(t,srcdir,key,False)
        meta = key_for(key,prev,srcdir)
        if not verify and not (p/'audit.json').exists():
            compute(t,p,srcdir,key,v,meta,w)
        rec,y = load(t,p,key,meta,w,verify)
        items.append(dict(day=d,pair=k,preserved=meta['preserved'],receipt=digest(p/'audit.json')))
        ok = 'limit' in rec and rec['limit']<=RAW
        if verify:
            r = review(t,key,rec,y)
            ok = r['passed']
            if not (p/'check.json').exists():
                write_json(p/'check.json',r)
            require(read(p/'check.json')==r,'Recomputed verification')
            results.append(dict(day=d,pair=k,passed=ok,receipt=digest(p/'check.json')))
        print('record',action,ix,mode,lane,d,k,ok,int(meta['preserved']),datetime.now().isoformat(),flush=True)
        if stop and len(items)>=stop:
            return
    record = dict(**design,items=items)
    require(design['sha256_lf']==fingerprints(FILES) and len(items)==88,'Complete fixed worker trial')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',record)
    require(read(folder/'index.json')==record,'Unchanged decisions')
    if verify:
        require(checked==fingerprints(check.FILES),'Independent verifier unchanged')
        second = dict(first=digest(folder/'index.json'),edition='B',sha256_lf=checked,items=results)
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',second)
        require(read(folder/'review.json')==second,'Original signed checks')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--lane',type=int,choices=(0,1),required=True)
    cli.add_argument('--action',choices=('run','verify','resume'),required=True)
    cli.add_argument('--until',type=datetime.fromisoformat)
    cli.add_argument('--stop',type=int)
    run(**vars(cli.parse_args()))
