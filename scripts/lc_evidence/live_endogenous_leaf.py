"""Quantity-responsive terminal projection. Earlier equilibrium conditions stay fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from multiprocessing import get_context, shared_memory
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_deep as deep, live_deep_verify as separate
from .record import (ROOT,read,write_json,private_directory,digest,check_hashes,require,fingerprints)

DOC = ROOT/'references/lc_evidence_live_endogenous_leaf_20261225.json'
P = read(DOC)
D = P['thresholds']
FILES = list(dict.fromkeys([*deep.FILES,DOC,Path(__file__).resolve()]))
gate = deep.gate
K = ('sc','mica','salt')


def conditional(t,x,v,child=None,scaled=True):
    if child is not None:
        return t.original_residual(x,v,child,scaled)
    z = t.allocation(x,v)
    m,p = t.m,t.m.p
    index = (1-z['omega'])*z['p0']**(1-p.epsilon)+z['omega']*z['pb']**(1-p.epsilon)-1
    labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
    clear = np.column_stack([index,labor,z['raw_bond_sum']])
    if scaled:
        clear /= np.array([1.,m.c0.wage,m.c0.output])
    cash = x.copy()
    cash[:,12:14] += (x[:,14:16]-t.h[:2])*(z['spot']-x[:,16])[:,None]
    goal = t.start(cash)
    virtual = v[:,:-6].copy()
    virtual[:,0] = goal[:,0]
    virtual[:,19:22] = goal[:,19:22]
    target = gate.co.root.cap.t.Tree.allocation(t,x,virtual)
    gap = v-goal
    if t.closure=='shared':
        gap[:,8:11] -= gap[:,7:8]
    A = x[:,6]+x[:,9:11]@p.ramp_weights
    def mc(b):
        return b['delta_MC']+p.alpha_q*(b['q']/A)**p.nu_q
    d = m.k+p.adjustment_q*(1.+p.beta)
    gap[:,0] = (mc(z)-mc(target)+m.share*(z['U']-target['U'])+d*(z['q']-target['q']))/m.c0.spot
    for j,k in enumerate(K,19):
        gap[:,j] = (z['entry_'+k]-target['entry_'+k])/m.marginal_scale
    qty = z['inv']/m.qref
    gap[:,17] = np.where(qty.real<gap[:,17].real,qty,gap[:,17])
    return np.column_stack((clear,gap[:,t.fixed],gate.co.root.cap.equations(z,m)))


def system(args):
    t = deep.system(args)
    require(t.fixed[0]==0 and t.nu==32,'Common controls')
    t.original_residual = t.residual
    t.residual = MethodType(conditional,t)
    return t


def args(study,mode,term):
    loc = study/'实据校核_20261225'
    return (study/'真实校准_20261225',loc/'双标尺A',loc/'仓量A',mode,term)


def parent(study,t,d):
    loc = study/'实据校核_20261225'
    if d<6:
        folder = loc/('库存底线A' if t.mode=='free' else '限仓树A')
        return deep.inherited(deep.system(args(study,t.mode,t.closure)),folder,d)
    folder = loc/'六期A'/f'{t.mode}_{t.closure}'
    r = read(folder/'audit.json')
    check_hashes(r,deep.FILES)
    require((r['source'],r['mode'],r['term'],r['depth'])==(t.artifact,t.mode,t.closure,6)
            and r['errors']['limit']<=D['raw'] and separate.digest(folder/'solution.npz')==r['artifact'],
            'Frozen numerical starting point')
    with np.load(folder/'solution.npz',allow_pickle=False) as a:
        return [a[f'v{j}'] for j in range(d+1)],r['artifact']


def initialize(par,depth,name):
    deep.WORK = system(par)
    deep.AREA = shared_memory.SharedMemory(name=name,create=False)
    deep.BLOCKS = deep.access(deep.AREA,deep.layout(deep.WORK,depth)[1])


@contextmanager
def arena(par,t,d,workers):
    size,dims = deep.layout(t,d)
    handle = shared_memory.SharedMemory(create=True,size=size)
    try:
        blocks = deep.access(handle,dims)
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                initializer=initialize,initargs=(par,d,handle.name)) as pool:
            yield pool,blocks
    finally:
        handle.close()
        handle.unlink()


def parity(pool,blocks,t,study):
    old,_ = parent(study,t,3)
    # Alter trial Q, so that the revised terminal equation is active in every test.
    old[-1][:,0] += 1.e-3
    x,v = t.init(3,old)
    s = t.eliminate(x,v)
    a = deep.backward(pool,t,blocks,x,v)
    err = max(separate.peak(b-c) for y,z in zip(a,s,strict=True) for b,c in zip(y,z,strict=True))
    require(err<=D['comparison'],'Schur consistency')
    return err

def drill(study,t,out):
    folder = study/'实据校核_20261225'/'六期A'/f'{t.mode}_{t.closure}'
    r = read(folder/'audit.json')
    check_hashes(r,deep.FILES)
    require(separate.digest(folder/'solution.npz')==r['artifact'] and r['depth']==6 and
            r['source']==t.artifact,'Source')
    affected = r['stock'][-1]['bad']
    require(affected>0,'No historical violations to check')
    failed,control = [],[]
    with separate.ZipFile(folder/'solution.npz') as f:
        with separate.matrix(f,'x6',(8**6,t.ns)) as states, separate.matrix(f,'v6',(8**6,t.nu)) as choices:
            for k in range(0,8**6,1024):
                x,v = states(1024),choices(1024)
                z = t.allocation(x,v)
                b = gate.co.audit.detail(t,x,z)['margins']
                bad = np.minimum.reduce([y for name,y in b.items() if name!='inv'])<=0.
                for i in np.flatnonzero(bad):
                    failed.append((k+int(i),x[i].copy(),v[i].copy()))
                for i in np.flatnonzero(~bad)[:max(0,affected-len(control))]:
                    control.append((k+int(i),x[i].copy(),v[i].copy()))
    require(len(failed)==len(control)==affected,'Archived leaf population')
    ids,x,v = map(np.array,zip(*(failed+control),strict=True))
    original = v.copy()
    def summary(v):
        z = t.allocation(x,v)
        a = gate.co.audit.detail(t,x,z)
        y = a['margins']
        m = t.m
        lam = z['mult'][:,:3]
        a = np.column_stack([z['a_'+r] for r in K])
        w = a*m.other/m.slopes
        own = (w*lam).sum(1)/w.sum(1)
        charge = z['mult'][:,3:]@m.mix
        groups = []
        for s in (slice(0,affected),slice(affected,None)):
            b = y['net_fee'][s]
            low = {key:int((val[s]<=0.).sum()) for key,val in y.items() if key!='inv' and (val[s]<=0.).any()}
            groups.append(dict(net=float(b.min()),gross=float(z['fee'][s].min()),
                            bad=low,q=float(z['q'][s].mean()),urgency=float((m.share*z['U'][s]).mean()),
                            mean_own=float(own[s].mean()),mean_toll=float(charge[s].mean()),
                            multipliers=int((own[s]>D['raw']).sum()),
                            no_rent=int(((b+own[s]-charge[s])<=0.).sum())))
        return groups
    before = summary(v)
    trace = []
    def size(h):
        return separate.peak(t.residual(x,h),t.residual(x,h,scaled=False))
    for _ in range(18):
        err = size(v)
        trace.append(err)
        if err<=D['internal']:
            break
        step = np.concatenate([t.block(x[i:i+64],v[i:i+64],None)[0] for i in range(0,len(x),64)])
        for b in range(11):
            trial = v+step/2**b
            if size(trial)<err:
                v = trial
                break
        else:
            break
    after = summary(v)
    f = out/'leaves.npz'
    with f.open('xb') as file:
        np.savez_compressed(file,row=ids,x=x,before=original,after=v)
    report = dict(sha256_lf=fingerprints(FILES),artifact=digest(f),parent=r['artifact'],
                  before=before,after=after,count=affected,trace=trace,error=size(v))
    write_json(out/'audit.json',report)
    print(affected,size(v),before[0],after[0],flush=True)


def solve(study,mode,term,depth,out,probe,workers,deadline):
    private_directory(out)
    par = args(study,mode,term)
    t = system(par)
    if probe:
        return drill(study,t,out)
    prior,archive = parent(study,t,depth)
    result = dict(sha256_lf=fingerprints(FILES),source=t.artifact,previous=archive,mode=mode,
                  term=term,depth=depth,workers=workers,passed=False)
    with np.errstate(all='raise',under='ignore'):
        if depth<6 and not workers:
            x,v = t.correct(depth,prior)
            trace = t.trace
            reason = 'internal' if trace[-1]['limit']<=D['internal'] else 'not_converged'
        else:
            require(workers>=1,'Worker count')
            with arena(par,t,depth,workers) as (pool,blocks):
                result['parity'] = parity(pool,blocks,t,study)
                x,v = t.init(depth,prior)
                trace = [dict(alpha=0.,**t.measure(x,v))]
                limit = datetime.fromisoformat(deadline) if deadline else None
                x,v,reason = deep.correct(pool,blocks,t,x,v,trace,out,limit,archive)
        result.update(termination=reason,artifact=deep.snapshot(out/'solution.npz',x,v),trace=trace)
        result.update(**deep.diagnostics.verify(t,x,v))
        if reason=='deadline':
            result['passed'] = False
    write_json(out/'audit.json',result)
    print(mode,term,depth,reason,result['passed'],result['errors']['limit'],
          [a['bad'] for a in result['stock']],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['free','near'],required=True)
    p.add_argument('--term',choices=['worker','shared'],required=True)
    p.add_argument('--depth',type=int,choices=P['depths'],required=True)
    p.add_argument('--workers',type=int,choices=range(7),default=0)
    p.add_argument('--deadline')
    p.add_argument('--probe',action='store_true')
    solve(**vars(p.parse_args()))
