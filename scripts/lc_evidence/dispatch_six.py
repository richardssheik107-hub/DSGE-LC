"""#627. Coherently re-solve d6 from the exact d5 renewal that failed at the root."""
import argparse
from pathlib import Path
import time
import numpy as np

from . import dispatch_roll_review as review, dispatch_parallel as parallel
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

REG=ROOT/'references/lc_evidence_dispatch_six_20261227.json'
P=read(REG)
roll=review.roll
d5,solver=roll.depth,roll.solver
FILES=list(dict.fromkeys([*review.FILES,*parallel.FILES,REG,Path(__file__).resolve()]))
EDGES=16*sum(8**j for j in range(6))


def order(cover):
    require(len(cover)==7 and min(cover)>0 and np.isfinite(cover).all() and max(cover)>min(cover),
            'Seven ordered, nonidentical positive points')
    high,low=int(np.argmax(cover)),int(np.argmin(cover))
    return [high,low]+[j for j in range(7) if j not in (low,high)]


def layout(x,v):
    require(len(x)==len(v)==7,'Exactly seven d6 layers')
    for items,n in ((x,27),(v,32)):
        for i,a in enumerate(items):
            require(a.shape==(8**i,n) and a.dtype==np.float64 and np.isfinite(a).all(),
                    'Full finite solutions')


def load(path,sha):
    require(digest(path)==sha,'Intact d6 tree')
    with np.load(path,allow_pickle=False) as a:
        require(len(a.files)==14 and set(a.files)=={k+str(i) for k in 'xv' for i in range(7)},
                'All and only d6 arrays')
        x,v=([a[k+str(i)] for i in range(7)] for k in 'xv')
    layout(x,v)
    return x,v


def trace(trial):
    rows=[]
    for item in trial['trace']:
        small=dict(item)
        for k in ('raw','score'):
            v=item[k]
            require(len(v)==7 and all(review.archive._number(a) for a in v),'Every d6 level measured')
            small[k]=v[:4]+[max(v[4:])]
        rows.append(small)
    if 'error' in trial:
        review.archive._error(dict(trial,trace=rows))
    else:
        review.archive._trace(rows)


def graft(parent,folder,record):
    x,v=parent
    require(len(x)==len(v)==6 and len(record['children'])==8,'Signed d5 root and all successors')
    grafted=[v[0].copy()]+[np.empty((8**j,32)) for j in range(1,7)]
    for k,case in enumerate(record['children']):
        sub=folder/f'child{k}'
        require(case['passed'] and case['child']==k and digest(sub/'result.json')==case['sha'],
                'Same accepted successor')
        cx,cv=d5.read_tree(sub/'tree.npz',read(sub/'result.json')['sha'])
        np.testing.assert_array_equal(x[1][k],cx[0][0])
        for j,layer in enumerate(cv):
            grafted[j+1][k*8**j:(k+1)*8**j]=layer
    return grafted


def prepare(base,root,arm,rank,edition):
    require(arm in P['arms'] and rank in range(7) and P['rule']==roll.PLAN['regime'] and
            edition in ('A','B'),'Fixed matched schedule')
    t,source,days,origin=roll.obtain(base,root,arm,0,edition)
    _,inputs,_=solver.prepare(base,P['rule'],edition)
    cover=[inputs(d,0)[0]['cover'] for d in days]
    pos=order(cover)[rank]
    key,_,_,parent,seals=source(pos)
    require(key['day']==days[pos] and key['sign']==1 and parent is not None,'Registered opening')
    path=root/'runs619'/arm/f'position{pos}'
    signed=read(root/'roll_review.json')
    idx=read(path/'index.json')
    record=idx['record']
    tag=dict(id=619,arm=arm,position=pos,origin=origin,seals=seals,
             sha256_lf=fingerprints(review.long.FILES))
    require(signed['sha256_lf']==fingerprints(review.FILES) and
            signed['receipts'][f'long_{arm}_{pos}']==digest(path/'review.json') and
            read(path/'review.json')==dict(edition='B',index=digest(path/'index.json'),stage=record['stage'])
            and idx==dict(tag,record=record) and record['stage']=='root_rejected',
            'Signed source continuation and exact reconciliation')
    review.adjudicate(record,0,True)
    seed=graft(parent,path,record)
    x,v=parent
    t.s=x[0][0].copy()
    with d5.model.installed(t,arm):
        z=roll.root_audit.roots(t,x,[v[0],seed[1],*v[2:]],key)
        require(z==record['renewed'],'Original renewal failure reproduced')
        before=d5.snapshot(t,x,v,key)
    return t,key,seed,dict(id=627,arm=arm,rank=rank,position=pos,day=key['day'],
                           sha256_lf=fingerprints(FILES),reference=digest(path/'review.json'),
                           before=before,layer=key['layer'])


def correct(t,folder,seed):
    """The caller selects a single parallel kernel and initial state before each solve."""
    t.trace=[]
    clock=time.monotonic()
    trial={}
    try:
        with np.errstate(all='raise',under='ignore'):
            X,V=t.correct(6,seed)
    except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as exc:
        trial.update(error=type(exc).__name__,detail=str(exc)[:220])
    else:
        layout(X,V)
        np.testing.assert_array_equal(t.s,X[0][0])
        trial['sha']=solver.save(folder/'tree.npz',X,V)
    trial.update(trace=t.trace,seconds=time.monotonic()-clock)
    write_json(folder/'trial.json',trial)


def inspect(t,folder,key):
    trial=read(folder/'trial.json')
    require(('sha' in trial)!=('error' in trial),'One d6 verdict')
    trace(trial)
    if 'error' in trial:
        return dict(passed=False,trial=digest(folder/'trial.json'),error=trial['error'])
    x,v=load(folder/'tree.npz',trial['sha'])
    checks=solver.screen.verify(t,x,v,key)
    require([c['sign'] for c in checks]==[1,0] and all(c['branches']==EDGES for c in checks)
            and checks[0]['limit']==trial['trace'][-1]['limit'],'Unchanged residual and branch counts')
    ok=all(c['passed'] for c in checks)
    return dict(passed=ok,trial=digest(folder/'trial.json'),checks=checks,
                after=d5.snapshot(t,x,v,key) if ok else None)


def signed(folder,head):
    require(read(folder/'registration.json')==head,'Bound d6 input')
    audit=read(folder/'audit.json')
    cert=dict(edition='B',source=digest(folder/'registration.json'),
              audit=digest(folder/'audit.json'),passed=audit['passed'])
    require(read(folder/'review.json')==cert and audit['trial']==digest(folder/'trial.json'),
            'Signed d6 reconstruction')
    files=['registration.json','trial.json','kernel.json','audit.json','review.json']
    if 'checks' in audit:
        files.append('tree.npz')
    review.archive._members(folder,files=files)
    require(audit['kernel']==digest(folder/'kernel.json'),'Stable kernel receipt')
    return audit


def run(base,root,arm,rank,action,workers):
    require(not root.resolve().is_relative_to(ROOT) and not root.resolve().is_relative_to(base.resolve()),
            'Private root outside prior inputs')
    verify=action=='verify'
    stamp=fingerprints(FILES)
    t,key,seed,head=prepare(base,root,arm,rank,'B' if verify else 'A')
    folder=root/'runs627'/arm/f'rank{rank}'
    require(folder.resolve()==root.resolve()/'runs627'/arm/f'rank{rank}','Private rank')
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',head)
    require(read(folder/'registration.json')==head,'Registered d6 renewal')
    with d5.model.installed(t,arm):
        if not verify and not (folder/'trial.json').exists():
            with parallel.installed(t,base,arm,workers) as counts:
                correct(t,folder,seed)
            write_json(folder/'kernel.json',dict(workers=workers,counts=counts))
        del seed
        record=inspect(t,folder,key)
        record['kernel']=digest(folder/'kernel.json')
    require(stamp==head['sha256_lf']==fingerprints(FILES),'One program')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',record)
    require(read(folder/'audit.json')==record,'Numerical replay')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'),passed=record['passed']))
        signed(folder,head)
    print('complete',arm,rank,action,record['passed'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('root','base'):
        cli.add_argument('--'+arg,required=True,type=Path)
    cli.add_argument('--workers',type=int,default=6)
    cli.add_argument('--arm',choices=P['arms'],required=True)
    cli.add_argument('--rank',type=int,choices=range(7),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(cli.parse_args()))
