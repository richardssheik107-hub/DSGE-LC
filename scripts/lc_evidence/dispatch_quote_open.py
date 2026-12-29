"""#780. Strip the target-announcement equation from D's historical opening proposal."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_opening_effect as effect, dispatch_local_resolve as direct,
               dispatch_buffer_metrics as metrics)
from .record import ROOT, read, require, write_json, digest, fingerprints


REG = ROOT/'references/lc_evidence_dispatch_quote_open_20261229.json'
FILES = list(dict.fromkeys([*effect.FILES,effect.PUBLIC,*direct.FILES,*metrics.FILES,
                            REG,Path(__file__).resolve()]))
original = direct.original
canonical = direct.pilot.canonical
DAYS = effect.PILOT
FIRST = (DAYS[0],0)


def signature():
    spec = read(REG)
    require(spec['id']==780 and tuple(spec['dates'])==DAYS and spec['pairs']==list(range(8))
            and tuple(spec['priority'])==FIRST and spec['gates']==dict(outer=1.e-8,internal=1.e-10,
            maxiter=18,backtrack=10,market=.01),'Three prespecified information treatments')
    return canonical(fingerprints(FILES))


def inputs(lab,edition):
    body = read(effect.PUBLIC)
    effect.verify(body)
    require(edition in ('A','B') and body['pilot']['representative'],'Material tangent control required')
    p = lab/'effect779'/f'panel{edition}.npz'
    require(digest(p)==body['private'],'Original projection panel')
    with np.load(p,allow_pickle=False) as file:
        # Neither the actual market cells nor the tangent score enter the new roots.
        a,b = (file['input_'+k] for k in ('joint','quote'))
    require(a.shape==b.shape==(22,2) and np.isfinite([a,b]).all(),'Fixed input transformations')
    return {d:(a[i].tolist(),b[i].tolist()) for i,d in enumerate(effect.DAYS) if d in DAYS}


def revised(t,X,key,proposal):
    prior,target = proposal
    require(prior==key['delta'] and prior!=target,'Nontrivial comparison with signed original control')
    state = original.screen.old.root(t,key['cover'],key['sign'],key['ratio'],target)
    candidate = original.model.opening(t.m,state)
    diff = np.zeros(27)
    diff[[0,23]] = target[0]-prior[0]
    diff[1] = target[1]-prior[1]
    require(np.max(abs(candidate-X[0][0]-diff))<1.e-12 and
            np.array_equal(np.delete(candidate,[0,1,23]),np.delete(X[0][0],[0,1,23])),
            'Target row removed, antecedent plan, coverage, composition and all other states fixed')
    return candidate,dict(key,delta=target)


def run(lab,edition,pilot=False,lane=None):
    code = signature()
    study,output = lab.parent.parent,lab/'quote780'
    require(not output.is_relative_to(ROOT) and output.resolve()==output and
            ((pilot and lane is None) or (not pilot and lane in range(8))),'Dedicated output and lane')
    proposals = inputs(lab,edition)
    if not pilot:
        first = read(output/FIRST[0]/'pair0'/'verify.json')
        require(first['passed'] and first['input']['source']==code,'Complete first signed pair')
    slot = 0 if pilot else lane
    tasks = [d for d in DAYS if ((d,slot)==FIRST)==pilot]
    source = direct.pilot.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',
                                         edition,slot,8)
    for d,k,j,t,(x,v),seal,_,key in source:
        if d not in tasks:
            continue
        require(k==slot and tasks[0]==d,'Chronology and paired lane')
        print(edition,d,k,flush=True)
        folder = output/d/f'pair{k}'
        temp = t.s
        try:
            with original.model.installed(t,'both'),direct.pilot.tangent.parallel._single_thread(),np.errstate(
                    all='raise',under='ignore'):
                t.s = x[0][0].copy()
                require(t.measure(x,v)['limit']<=1.e-8,'Original equilibrium intact')
                faces = direct.pilot.obs.faces(t,x,v)
                opening,updated = revised(t,x,key,proposals[d])
                t.s = opening
                header = dict(id=780,source=code,origin=seal,delta=updated['delta'],layer=j)
                init = folder/'registration.json'
                if edition=='A' and not init.exists():
                    write_json(init,header)
                require(header==read(init),'Same D control and prior-quote projection')
                path = folder/'trial.json'
                if edition=='A' and not path.exists():
                    attempt = direct.attempt(t,folder,v,j,opening,faces)
                    require(code==signature(),'Solver stayed fixed')
                    write_json(path,attempt)
                trial = read(path)
                solution = direct.replay(t,folder,trial,v,j,opening,faces)
                if edition=='B':
                    checks = [] if solution is None else original.screen.verify(t,*solution,updated)
                    ok = bool(trial['numerical'] and len(checks)==2 and all(r['passed'] and
                              r['branches']==9360 for r in checks))
                    review = dict(input=header,trial=digest(path),checks=checks,passed=ok)
                    require(code==signature(),'Stable audit implementation')
                    direct.retained(folder/'verify.json',review)
                    print('Accepted',ok,flush=True)
                print('Solved',trial['numerical'],len(trial['trace'])-1,flush=True)
        finally:
            t.s = temp
        tasks.pop(0)
        if not tasks:
            break
    source.close()
    require(not tasks,'No missing D starts')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--edition',choices=('A','B'),required=True)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument('--pilot',action='store_true')
    select.add_argument('--lane',type=int,choices=range(8))
    run(**vars(p.parse_args()))
