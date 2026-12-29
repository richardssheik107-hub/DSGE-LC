"""#803. Signed current D policy, zero embedding and a fixed derivative probe."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_pool_summary as gate, dispatch_pool_audit as audit,
               dispatch_buffer_solve as previous)
from .record import ROOT,read,require,fingerprints,digest


model = audit.model
base = previous.pre.legacy
canonical = previous.canonical
plain = previous.plain
REG = ROOT/'references/lc_evidence_dispatch_pool_trial_20261229.json'
S = read(REG)
FILES = list(dict.fromkeys([*gate.FILES,gate.PUBLIC,*audit.FILES,*previous.FILES,
                REG,Path(__file__).resolve()]))
DAYS = tuple(S['dates'])
FIRST = tuple(S['priority'])
FOLDER = 'trial803'
T = S['tolerance']


def signature():
    require(DAYS==('2025-05','2025-08','2025-12','2026-01','2026-03') and T==1.e-8
        and S['pairs']==list(range(8)) and FIRST==('2025-12',0) and
        (S['id'],S['target'],S['minstep'],S['maxlevels'])==(803,1.e-10,1./64,24)
        and all(S[k]==previous.SPEC[k] for k in ('target','maxiter','backtrack')),
        'Fixed pilot and numerical budget')
    return canonical(fingerprints(FILES))


def addresses(lab,edition,lane):
    study = lab.parent.parent
    return base.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,lane,8)


def directory(lab):
    path = lab/FOLDER
    require(lab.is_absolute() and not path.is_relative_to(ROOT) and path.resolve()==path,'Private probes')
    return path


def trigger():
    r = read(gate.PUBLIC)
    gate.verify(r)
    require(r['rising']['addresses'][5]>0 and r['bounds']['pooled_D']==0
            and all(r['windows'][k][5]>0 for k in ('2025-12','2026-01')),
            'Evidence of distinct non-expansion address shifts and order response')


def embedding(core,X,V):
    rows = []
    with model.installed(core,0.) as t:
        states = t.state(V)
        for j,(x,v,r) in enumerate(zip(X,V,states,strict=True)):
            require(x.shape==(8**j,27) and v.shape==(8**j,32),'Original layers')
            z = core.allocation(x,v)
            new = t.allocation(x,v)
            child = None if j==4 else V[j+1]
            row = dict(movement=audit.peak(r-x),levels=audit.peak(*(new[k]-q for k,q in z.items())))
            for name,scaled in [('raw',False),('normalized',True)]:
                a = core.residual(x,v,child,scaled)
                b = t.residual(x,v,child,scaled)
                row[name] = audit.peak(a,b,a-b)
            require(max(row.values())<=T,'Layer-by-layer D embedding')
            rows.append(row)
    return rows


def probe(core,x,v,key):
    record = dict(embedding=embedding(core,x,v))
    with model.installed(core,0.) as zero:
        check = audit.verify(zero,x,v,key)
        require(all(a['passed'] for a in check),str([(a['failed'],a['bad']) for a in check]))
        record['reference'] = check
    with model.installed(core,1.) as t:
        record['parent'] = audit.leaf.derivatives(t,x[0][0],v[0][0],v[1])
        record['terminal'] = audit.leaf.derivatives(t,x[-1][0],v[-1][0])
    return plain(record)


def run(lab,edition):
    trigger()
    code = signature()
    folder = directory(lab)
    folder.mkdir(exist_ok=True)
    for d,k,j,core,(x,v),seal,_,key in addresses(lab,edition,FIRST[1]):
        if (d,k)!=FIRST:
            continue
        state = core.s
        try:
            core.s = x[0][0].copy()
            with base.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                result = probe(core,x,v,key)
        finally:
            core.s = state
        body = dict(id=803,source=code,day=d,pair=k,j=j,start=canonical(seal),checks=result)
        require(code==signature() and j==1,'Fixed code and initial layer')
        if edition=='B':
            require(body==read(folder/'probeA.json'),'Same signed probes')
        gate.old.store(folder/f'probe{edition}.json',body)
        print(edition,result['parent'],result['terminal'])
        return
    raise ValueError('Missing signed input')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    run(**vars(cli.parse_args()))
