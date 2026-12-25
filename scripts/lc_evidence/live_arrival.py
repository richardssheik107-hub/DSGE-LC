"""#441. Re-solve the two earlier, energy-matched demand timings. No real-outcome targeting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from multiprocessing import get_context, shared_memory
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_timed_report as old, live_deep_credit as d
from .record import (ROOT, VERIFY, read, require, digest, check_hashes, fingerprints,
                     private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_arrival_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*old.FILES,old.OUT,*d.FILES,d.OUT,DOC,Path(__file__).resolve()]))
deep = d.deep


def system(study,ix,mode,version):
    home = study/'实据校核_20261225'
    t = old.src.system(study/'真实校准_20261225',home/('双标尺'+version),5 if version=='A' else 4,
                       home/('分期解'+version),ix,mode,P['term'])
    require(ix in P['timings'] and mode in P['modes'] and t.id==6 and t.ns==27 and t.nu==32
            and not t.extra and t.closure=='worker','Fixed arrivals')
    t.s = old.direct.center(t).copy()
    t.original_residual = t.residual
    t.residual = MethodType(d.end.branch.conditional,t)
    t.unconstrained,t.inner = t.equations,t.residual
    t.equations,t.residual = MethodType(d.credit.equations,t),MethodType(d.credit.residual,t)
    t.consumption = 3+list(t.fixed).index(9)
    require(t.consumption==9 and deep.CFG['iterations']==18 and deep.CFG['backtrack']==10,
            'Same boundary and pre-existing tolerance')
    return t


def original(study,t,depth):
    f = study/'实据校核_20261225'/'时序树A'/f's{t.ix:02}'/t.mode/t.closure/f'd{depth}'
    r,v = old.src.inspect(t,f,depth)
    witness = next(c for c in old.validate(read(old.OUT))['rows'] if
                   (c['ix'],c['mode'],c['term'],c['depth'])==(t.ix,t.mode,t.closure,depth))
    require(witness['passed'] and r['passed'] and r['artifact']==witness['artifact'] and
            witness['archive']==digest(f/'audit.json'),'Original timing and decision')
    return r['artifact'],v


def initialize(params,depth,name):
    deep.WORK = system(*params)
    deep.AREA = shared_memory.SharedMemory(name=name,create=False)
    deep.BLOCKS = deep.access(deep.AREA,deep.layout(deep.WORK,depth)[1])


@contextmanager
def arena(params,t,depth,workers):
    size,dims = deep.layout(t,depth)
    handle = shared_memory.SharedMemory(create=True,size=size)
    try:
        blocks = deep.access(handle,dims)
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                 initializer=initialize,initargs=(params,depth,handle.name)) as pool:
            yield pool,blocks
    finally:
        handle.close()
        handle.unlink()


def parity(pool,t,blocks,study):
    _,trial = original(study,t,3)
    trial[-1][:,0] += 1.e-3
    x,v = t.init(3,trial)
    s = t.eliminate(x,v)
    a = deep.backward(pool,t,blocks,x,v)
    diff = max(float(np.abs(w-z).max()) for i,j in zip(a,s,strict=True) for w,z in zip(i,j,strict=True))
    require(diff<=deep.D['serial'],'Serial vs parallel')
    return diff


def folder(archive,ix,mode,depth):
    return archive/f's{ix:02}'/mode/f'd{depth}'


def read_solution(t,path,depth):
    r = read(path/'audit.json')
    check_hashes(r,FILES)
    require((r['policy'],r['mode'],r['ix'],r['depth'])==(t.artifact,t.mode,t.ix,depth) and
            (r['timing']==[t.m.now,t.m.later,t.m.end]) and r['scale']==t.m.primitive[0],
            'Source policy and physical units')
    require(digest(path/'solution.npz')==r['artifact'],'Stored solution')
    with np.load(path/'solution.npz',allow_pickle=False) as f:
        v = [f[f'v{k}'] for k in range(depth+1)]
        x = t.state(v)
        for j,state in enumerate(x):
            np.testing.assert_allclose(f[f'x{j}'],state,rtol=0.,atol=1.e-11)
    require(t.measure(x,v)['limit']==r['trace'][-1]['limit'],'Raw recheck')
    return r,x,v


def solve(study,archive,ix,mode,depth,workers,deadline):
    params = (study,ix,mode,'A')
    t = system(*params)
    dest = private_directory(folder(archive,ix,mode,depth))
    require(not (dest/'audit.json').exists() and 1<=workers<=8,'Fresh attempt')
    if depth==5:
        origin,prior = original(study,t,5)
    else:
        require(depth==6 and mode=='free','Earlier free horizon')
        from . import live_arrival_verify as check
        record,xx,prior = read_solution(t,folder(archive,ix,mode,5),5)
        require(record['reason']!='deadline' and
                d.accepted(check.tree(t,xx,prior),record['trace'][-1]['limit']),'Parent feasibility')
        origin = record['artifact']
    x,v = t.init(depth,prior)
    trace = [dict(alpha=0.,**t.measure(x,v))]
    print('Start',ix,mode,depth,trace[0]['limit'],flush=True)
    parity_error = None
    if trace[0]['limit']<=deep.CFG['internal']:
        reason = 'prior_pass'
    else:
        with arena(params,t,depth,workers) as (pool,blocks):
            parity_error = parity(pool,t,blocks,study)
            print('Parity',parity_error,flush=True)
            x,v,reason = deep.correct(pool,blocks,t,x,v,trace,dest,deadline,origin)
    artifact = deep.snapshot(dest/'solution.npz',x,v)
    result = dict(sha256_lf=fingerprints(FILES),mode=mode,ix=ix,depth=depth,previous=origin,
                  timing=[t.m.now,t.m.later,t.m.end],scale=t.m.primitive[0],reason=reason,workers=workers,
                  policy=t.artifact,artifact=artifact,trace=trace,parity=parity_error)
    write_json(dest/'audit.json',result)
    print('Saved',ix,mode,depth,reason,trace[-1]['limit'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--ix',type=int,choices=P['timings'],required=True)
    p.add_argument('--mode',choices=P['modes'],required=True)
    p.add_argument('--depth',type=int,choices=[5,6],required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--deadline',type=datetime.fromisoformat)
    a = p.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT),'Private solutions')
    solve(**vars(a))
