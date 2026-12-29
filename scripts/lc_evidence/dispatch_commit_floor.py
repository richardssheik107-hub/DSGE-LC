"""#793. CES receipt floors on every registered joint branch. No change of policy."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from . import (dispatch_commit_resources as resource, dispatch_commit_ces as ces,
               dispatch_commit_replay as replay)
from .record import ROOT,read,digest,fingerprints,require


job = replay.job
old = job.old
trial = job.trial
mod = trial.mod
STAGES = ces.STAGES
REG = ROOT/'references/lc_evidence_dispatch_commit_floor_20261229.json'
FILES = list(dict.fromkeys([*replay.FILES,replay.PUBLIC,*resource.FILES,*ces.FILES,
                           REG,Path(__file__).resolve()]))
FOLDER = 'floors793'


def signature():
    require(read(REG)['tolerance']==dict(gate=ces.T,lp=job.seq.TOL,band=.01),
            'Original equations and certified linear tolerance')
    return old.canonical(fingerprints(FILES))


def winners(lab):
    public = read(replay.PUBLIC)
    replay.verify(public)
    w = lab/job.FOLDER/'witnesses.json'
    require(digest(w)==public['archive'],'All active addresses')
    entries = read(w)['records']
    return {k:v for k,v in entries.items() if v['comparison']['continued']['label']!='excluded'}


def goods(entry,z,i):
    (raw,panel,_,_,_,_),_ = entry
    for k in ('P1','P2','Q1','Q2','flex1','flex2','picked1','picked2'):
        require(np.max(abs(z[k]-raw[k][i]))<1.e-10,'Same pricing and physical address')
    f,h = [old.item(panel[k],i) for k in ('first','second')]
    p = ces.parameters(z,f,h)
    Y,w,N = ces.totals(p,p['flex'])
    both = lambda k:np.r_[z[k+'1'],z[k+'2'].ravel()]
    cw = w/(N+p['Q']/p['al'])
    err = float(max(abs(Y-both('output')).max(),abs(w-both('wage')).max(),
                abs(cw-np.r_[z['cons1'][:,0],z['cons2'][...,0].ravel()]).max()))
    require(err<ces.T,'Original worker and all final markets')
    low,hi = ces.intervals(p)
    return p,low,dict(error=err,low=float(np.min(low)),width=float(np.max(hi-low)),
                      gamma=p['gamma'],slack=float(np.min(p['flex']-low)))


def candidate(p,c,system,q0,x,lower):
    f = c['F']@x
    Q = q0*np.r_[system['q1']@x,(system['q2']@x).ravel()]
    income = ces.net(p,f,Q,Q)
    gap = np.maximum(0.,p['pressure']-income).max(axis=1)
    require(np.isfinite(gap).all() and np.all(np.diff(gap)>=-1.e-12) and
            not np.any((gap<=ces.T)&((lower-f).max(axis=1)>1.e-9)),
            'All receipt bounds implied by actual output and spending')
    return gap.tolist()


def examine(problem,p,lower,band,edition,points):
    z,b,c,recheck = problem
    need = trial.theory.hull(z,b,band,True)
    prior = [candidate(p,c,b['system'],z['Q'],x,lower) for x in points]
    out = dict(witness_gaps=prior,stages=[])
    certs = []
    for j,name in enumerate(STAGES):
        if j and not out['stages'][-1]['accept']:
            out['stages'].append(dict(accept=False,subset=True))
            continue
        floor = lower[j,:,None]*c['e']-c['F']
        R = np.vstack((need,mod.expand(floor,mod.JOINT)))
        # A strict witness would contradict any certified exclusion.
        ok,w,stat = trial.solver.solve(R,edition)
        require(ok or not any(a[j]<=ces.T for a in prior),'Inner witness contradicts LP')
        out['stages'].append(dict(accept=ok,stats=stat))
        certs.append(w)
    return out,certs


def run(lab,edition,lane):
    started = perf_counter()
    place = lab/FOLDER
    require(place.resolve()==place and not place.is_relative_to(ROOT),'Local raw checks')
    place.mkdir(parents=True,exist_ok=True)
    path = place/f'{edition}{lane}.json'
    require(not path.exists() and not path.with_suffix('.npz').exists(),'New budget audit')
    code = signature()
    roster = winners(lab)
    dataset = job.seq.inputs(lab,edition)
    costs = dict(resource.load(lab,edition))
    records,parents,proofs = {},{},[]
    with ExitStack() as stack:
        saved = {}
        for e in 'AB':
            for pilot in (False,True):
                q = job.path_for(lab,pilot,e,lane)
                require(digest(q.with_suffix('.npz'))==read(q)['sha'] and
                        read(q)['source']==job.signature(),'Frozen point inputs')
                saved[e,pilot] = stack.enter_context(np.load(q.with_suffix('.npz'),allow_pickle=False))
        cache = {}
        for key,a in roster.items():
            d,i,s,t,band,pilot = a['address']
            if i%8!=lane:
                continue
            entry = dataset[d]
            if (d,i) not in cache:
                p,lo,status = goods(entry,old.item(costs[d],i),i)
                parents[f'{d}_{i}'] = status
                cache[d,i] = p,lo
            p,lo = cache[d,i]
            problem = trial.problem(entry,i,s,t)
            lower = ces.select(lo,s)
            points = [saved[e,pilot][f'{key}_{track}_x'] for e,a1 in zip('AB',a['allocations'],strict=True)
                      for track,w in a1.items() if w.get('continued')]
            out,cert = examine(problem,p,lower,bool(band),edition,points)
            records[key] = out
            proofs.extend(cert)
            if len(records)%100==0:
                print(edition,lane,key,len(records),round(perf_counter()-started,2),flush=True)
    require(code==signature() and len(proofs)>0,'Stable budget equations')
    lengths = np.cumsum([len(x) for x in proofs])
    np.savez(path.with_suffix('.npz'),ends=lengths,values=np.concatenate(proofs))
    old.store(path,dict(id=793,source=code,edition=edition,lane=lane,
                        records=records,parents=parents,proof=digest(path.with_suffix('.npz'))))
    print(edition,lane,len(records),'complete',round(perf_counter()-started,2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument('--edition',choices=('A','B'),required=True)
    parser.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(parser.parse_args()))
