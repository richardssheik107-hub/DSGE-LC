"""Full six-step re-solve. Shared arrays carry Schur derivatives, never approximate node values."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from multiprocessing import get_context, shared_memory
from pathlib import Path
import time

import numpy as np

from . import live_timedtree as diagnostics
from .record import (ROOT,require,read,fingerprints,private_directory,digest,write_json)

gate = diagnostics.gate
DOC = ROOT/'references/lc_evidence_live_deep_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*diagnostics.FILES,DOC,Path(__file__).resolve()]))
DEPTH = P['horizon']
D = P['gate']
CFG = gate.co.P


def system(args):
    run,root,portfolio,mode,term = args
    base = run,root,5,P['case'],term
    if mode=='near':
        t = gate.quota.Quota(*base,portfolio,mode)
    else:
        t = gate.floor.Floor(*base)
    t.mode = mode
    require(t.lam==1. and CFG['internal']==D['internal'] and
            CFG['iterations']==18 and CFG['backtrack']==10 and
            t.m.now==.25 and t.m.later==.5 and t.m.end==.25,'Full scale')
    return t


def inherited(t,parent,d):
    f = parent/'c006'/t.closure/f'd{d}'/'direct'
    src = gate.floor
    if t.mode=='near':
        f = parent/'c006'/'near'/t.closure/f'd{d}'
        src = gate.quota
    r = read(f/'audit.json')
    require(r['sha256_lf']==fingerprints(src.FILES) and r['policy']==t.artifact and
            r['case']==6 and r['closure']==t.closure and r['depth']==d and r['passed']
            and (r.get('lam')==1. if t.mode=='free' else r['position']==t.position_source)
            and digest(f/'solution.npz')==r['artifact'],'Parent witness')
    with np.load(f/'solution.npz',allow_pickle=False) as ar:
        v = [ar[f'v{j}'] for j in range(d+1)]
        x = t.state(v)
        for j,row in enumerate(x):
            np.testing.assert_allclose(ar[f'x{j}'],row,rtol=0,atol=1e-11)
    require(t.errors(x,v)['limit']<=D['raw'],'Parent equations')
    return v,r['artifact']


def layout(t,depth):
    dims = {}
    offset = 0
    for j in range(depth+1):
        for k,width in [('x',(t.ns,)),('v',(t.nu,)),('g',(t.nu,)),('H',(t.nu,t.ns))]:
            shape = (8**j,*width)
            dims[j,k] = shape,offset
            offset += 8*int(np.prod(shape))
    return offset,dims


def access(ar,dims):
    return {k:np.ndarray(shape,np.float64,buffer=ar.buf,offset=start)
            for k,(shape,start) in dims.items()}


def initialize(args,depth,name):
    global WORK,AREA,BLOCKS
    WORK = system(args)
    AREA = shared_memory.SharedMemory(name=name,create=False)
    BLOCKS = access(AREA,layout(WORK,depth)[1])


def piece(t,a,j,depth,lo,hi):
    child = None
    if j<depth:
        child = [a[j+1,k][8*lo:8*hi].reshape(hi-lo,8,*a[j+1,k].shape[1:])
                 for k in ('v','g','H')]
    a[j,'g'][lo:hi],a[j,'H'][lo:hi] = t.block(a[j,'x'][lo:hi],a[j,'v'][lo:hi],child)


def work(job):
    j,d,lo,hi,chunk = job
    with np.errstate(all='raise',under='ignore'):
        for k in range(lo,hi,chunk):
            piece(WORK,BLOCKS,j,d,k,min(k+chunk,hi))
    return hi-lo


def backward(pool,t,a,x,v):
    depth = len(v)-1
    for j in range(depth,-1,-1):
        n = len(v[j])
        a[j,'x'][:] = x[j]
        a[j,'v'][:] = v[j]
        chunk = 84 if j==depth else 10
        tile = 6*chunk
        jobs = [(j,depth,lo,min(lo+tile,n),chunk) for lo in range(0,n,tile)]
        if n<=chunk:
            piece(t,a,j,depth,0,n)
        else:
            require(sum(pool.map(work,jobs))==n,'Schur partitions')
    return [(a[j,'g'],a[j,'H']) for j in range(depth+1)]


@contextmanager
def arena(args,t,depth,workers):
    size,dims = layout(t,depth)
    handle = shared_memory.SharedMemory(create=True,size=size)
    try:
        blocks = access(handle,dims)
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                initializer=initialize,initargs=(args,depth,handle.name)) as pool:
            yield pool,blocks
    finally:
        handle.close()
        handle.unlink()


def parity(pool,t,blocks,source):
    # Reconstruct the third horizon from two periods of controls. This makes
    # the constant term nonzero and exercises the terminal active sets too.
    x,v = t.init(3,inherited(t,source,2)[0])
    serial = t.eliminate(x,v)
    block = backward(pool,t,blocks,x,v)
    err = max(float(abs(a-b).max()) for s,r in zip(serial,block,strict=True)
              for a,b in zip(s,r,strict=True))
    y,u = t.trial(x,v,serial,.125)
    z,w = t.trial(x,v,block,.125)
    delta = max(float(abs(a-b).max()) for a,b in zip(y+u,z+w,strict=True))
    require(max(err,delta)<=D['serial'],'Parallel derivative and step check')
    return dict(derivatives=err,trial=delta)


def snapshot(file,x,v):
    with file.open('xb') as f:
        np.savez_compressed(f,**{k+str(j):u for k,w in [('x',x),('v',v)] for j,u in enumerate(w)})
    return digest(file)


def correct(pool,blocks,t,x,v,trace,dest,limit,archive):
    while len(trace)<=CFG['iterations']:
        if trace[-1]['limit']<=CFG['internal']:
            return x,v,'internal'
        if limit and datetime.now()>=limit:
            return x,v,'deadline'
        start = time.perf_counter()
        step = backward(pool,t,blocks,x,v)
        for i in range(CFG['backtrack']+1):
            alpha = 2.**(-i)
            try:
                X,V = t.trial(x,v,step,alpha)
                status = t.measure(X,V)
            except (ValueError,ArithmeticError,RuntimeWarning):
                continue
            if status['merit']<trace[-1]['merit']:
                x,v = X,V
                trace.append(dict(alpha=alpha,**status))
                name = f'iter{len(trace)-1:02}'
                with (dest/(name+'.npz')).open('xb') as file:
                    np.savez_compressed(file,**{f'v{j}':a for j,a in enumerate(v)})
                write_json(dest/(name+'.json'),dict(trace=trace,iteration=len(trace)-1,
                           case=[t.mode,t.closure,archive],
                           artifact=digest(dest/(name+'.npz')),sha256_lf=fingerprints(FILES)))
                print('Update',len(trace)-1,alpha,status['limit'],round(time.perf_counter()-start,1),flush=True)
                break
        else:
            return x,v,'backtracking'
    return x,v,'iterations'


def run(run,local,hedges,parent,dest,mode,term,workers,smoke,deadline,resume):
    args = run,local,hedges,mode,term
    require([mode,term] in P['steps'] and 1<=workers<=8,'Design')
    limit = datetime.fromisoformat(deadline) if deadline else None
    t = system(args)
    d = 3 if smoke else DEPTH
    private_directory(dest)
    old,archive = inherited(t,parent,2 if smoke else d-1)
    trace = []
    result = dict(sha256_lf=fingerprints(FILES),source=t.artifact,previous=archive,mode=mode,
                  term=term,depth=d,workers=workers,smoke=smoke,passed=False)
    if resume:
        meta = read(resume.with_suffix('.json'))
        require(meta['sha256_lf']==result['sha256_lf'] and digest(resume)==meta['artifact'] and
                meta['case']==[mode,term,archive] and len(meta['trace'])==meta['iteration']+1,
                'Iteration restart')
        with np.load(resume,allow_pickle=False) as a:
            old = [a[f'v{j}'] for j in range(d+1)]
        trace = meta['trace']
        result['restart'] = meta['artifact']
    print('Begin',mode,term,d,workers,datetime.now().isoformat(),flush=True)
    try:
        with np.errstate(all='raise',under='ignore'):
            with arena(args,t,d,workers) as (pool,blocks):
                result['parity'] = parity(pool,t,blocks,parent)
                print('Serial check',result['parity'],flush=True)
                if smoke:
                    write_json(dest/'smoke.json',result)
                    return
                x,v = t.init(d,old)
                status = t.measure(x,v)
                if trace:
                    require(status=={k:trace[-1][k] for k in status},'Restart residuals')
                else:
                    trace.append(dict(alpha=0.,**status))
                print('Initial',len(trace)-1,status['limit'],flush=True)
                x,v,reason = correct(pool,blocks,t,x,v,trace,dest,limit,archive)
            result.update(termination=reason,artifact=snapshot(dest/'solution.npz',x,v))
            check = diagnostics.verify(t,x,v)
            result.update(**check)
            if reason=='deadline':
                result['passed'] = False
    except (ArithmeticError,RuntimeWarning,RuntimeError,ValueError,AssertionError,np.linalg.LinAlgError) as e:
        result.update(exception=type(e).__name__,detail=str(e)[:250])
    result.update(trace=trace)
    write_json(dest/'audit.json',result)
    print('Result',mode,term,result.get('termination'),result['passed'],result.get('detail'),flush=True)
    if 'exception' in result:
        raise RuntimeError('Review numerical or execution error before continuing')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('run','local','hedges','parent','dest'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mode',choices=['free','near'],required=True)
    p.add_argument('--term',choices=['worker','shared'],required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--deadline')
    p.add_argument('--resume',type=Path)
    run(**vars(p.parse_args()))
