"""#815. Verify eligibility, the original tree, signs and new derivative columns."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_pool_probe as prev, dispatch_arrival_model as model,
               dispatch_arrival_audit as audit, dispatch_arrival_probe as warm,
               dispatch_dependence_shocks as compare)
from .record import ROOT,read,fingerprints,require


S = model.SPEC
DAYS, FIRST = tuple(S['dates']),tuple(S['priority'])
T = S['tolerance']
base,canonical,plain = prev.base,prev.canonical,prev.plain
directory_document = ROOT/'docs/813_lc_dispatch_arrival_evidence.md'
FILES = list(dict.fromkeys([*prev.FILES,*model.FILES,*audit.FILES,*warm.FILES,warm.PUBLIC,
                            *compare.FILES,compare.PUBLIC,directory_document,Path(__file__).resolve()]))
addresses = prev.addresses


def signature():
    require(DAYS==('2025-02','2025-08','2025-12','2026-03','2026-04') and FIRST==('2025-08',0)
            and S['pairs']==list(range(8)) and T==1.e-8
            and all(S[k]==prev.S[k] for k in ('target','maxiter','backtrack','minstep','maxlevels')),
            'Registered scope and numerical budget')
    return canonical(fingerprints(FILES))


def directory(lab):
    folder = lab/'trial815'
    require(lab.is_absolute() and folder.resolve()==folder and not folder.is_relative_to(ROOT),
            'Private solutions')
    return folder


def trigger():
    require('z_m' in compare.verify(read(compare.PUBLIC)) and directory_document.exists(),
            'Cost sign flagged and evidence reviewed')
    probe = read(warm.PUBLIC)
    warm.verify(probe)
    q = probe['summary']
    require(all(q[k]['spread']['nonconstant']==q[k]['spread']['parents'] for k in ('first','second'))
            and q['paths_short']==0 and min(q['stocks'][k]['min'] for k in ('first','second'))>0.,
            'Distinct policy, interior common-flow test across all signed windows')


def embedding(core,X,V):
    t = model.Arrival(core,0.)
    initial = t.seed(X,V)
    x = t.state(initial)
    same = max(float(np.max(abs(a[:,:27]-b))) for a,b in zip(x,X,strict=True))
    measure = t.measure(x,initial)
    levels = 0.
    for a,b,u,v in zip(x,X,initial,V,strict=True):
        changed = t.allocation(a,u)
        levels = max(levels,audit.peak(*(changed[k]-z for k,z in core.allocation(b,v).items())))
    require(max(same,levels,measure['limit'])<=T,'Identical D plus auxiliary posts')
    return dict(states=same,allocation=levels,limit=measure['limit'])


def columns(t,old_x,old_v):
    v = t.seed(old_x,old_v)
    x = t.state(v)
    record = []
    for layer in range(4):
        x0,v0,child = x[layer][:1],v[layer][:1],v[layer+1][:8]
        for name,k in [('receipt',27),('posted',32)]:
            state = name=='receipt'
            if (x0 if state else v0).shape[1]<=k:
                continue
            def evaluate(step):
                dtype = np.result_type(step,float)
                a,b = x0.astype(dtype),v0.astype(dtype)
                (a if state else b)[0,k] += step
                z = t.allocation(a,b)
                y = t.move(a,z)[0]
                f = t.allocation(y,child.astype(dtype))
                return np.concatenate([y.ravel(),z['raw_end'].ravel(),z['raw_cost'],
                                       z['next_bonds'].ravel(),z['point_price'],z['q_sc'],
                                       t.equations(a,z,f,False).ravel(),t.equations(a,z,f,True).ravel()])
            derivative = evaluate(1.e-23j).imag/1.e-23
            err = [float(np.max(abs((evaluate(h)-evaluate(-h))/(2*h)-derivative)))
                   for h in (2.e-6,1.e-6)]
            slopes = derivative[:8*x[layer+1].shape[1]].reshape(8,-1)
            require(np.isfinite(derivative).all() and max(err)<=T and
                    np.max(abs(slopes[:,25 if state else 27]-1.))<=T,
                    f'Layer {layer} {name} changed equation derivatives: {err}')
            record.append(dict(layer=layer,name=name,errors=err))
    require(len(record)==6,'Three posted and three inherited coordinates')
    return record


def run(lab,edition):
    trigger()
    folder = directory(lab)
    code = signature()
    for d,k,j,core,(x,v),seal,_,key in addresses(lab,edition,FIRST[1]):
        if (d,k)!=FIRST:
            continue
        saved = core.s
        try:
            core.s = x[0][0].copy()
            with base.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                identical = embedding(core,x,v)
                full = model.Arrival(core,1.)
                checked = columns(full,x,v)
                answer = plain(dict(id=815,source=code,start=canonical(seal),first=[d,k],
                                    embedding=identical,columns=checked))
        finally:
            core.s = saved
        require(j==1 and signature()==code,'Stable first history')
        if edition=='B':
            require(answer==read(folder/'probeA.json'),'Independent preparation')
        compare.old.save(folder/f'probe{edition}.json',answer)
        print(edition,answer)
        return
    raise ValueError('No priority opening')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    run(**vars(cli.parse_args()))
