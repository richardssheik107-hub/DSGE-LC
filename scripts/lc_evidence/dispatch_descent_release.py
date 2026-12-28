"""#717. Does the #713 numerical direction descend on the full failed tree?"""
from contextlib import ExitStack
from pathlib import Path
import argparse
import numpy as np

from . import dispatch_renew_release as parent, dispatch_log_schur as log, dispatch_nested_release as nested
from .record import ROOT, require, read, write_json, fingerprints, private_directory, digest

REG=ROOT/'references/lc_evidence_dispatch_descent_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_descent_20261228.json'
FILES=list(dict.fromkeys([*parent.FILES,parent.PUBLIC,*nested.FILES,nested.PUBLIC,
                          *log.FILES,REG,Path(__file__).resolve()]))
init=parent.solve.init
tp=init.tp
parallel=tp.parallel


def signature():
    return parent.canonical(fingerprints(FILES))


def initialize(base,sig,depth,name):
    t=parallel.live_arrival.system(base.parent,1,'near','A')
    with ExitStack() as worker:
        worker.enter_context(parallel.model.installed(t,'both'))
        worker.enter_context(tp.terminal(t))
        require(parallel._signature(t)==sig,'Same projected tree per worker')
        tp._attach(worker,log.SchurView(t),depth,name)


def search(t,x,v,step,initial):
    attempts=[]
    for i in range(11):
        a=2.**(-i)
        try:
            X,V=t.trial(x,v,step,a)
            candidate=t.measure(X,V)
        except (ArithmeticError,ValueError,RuntimeWarning) as e:
            attempts.append(dict(alpha=a,error=type(e).__name__))
            continue
        attempts.append(dict(alpha=a,**candidate))
        if candidate['merit']<initial['merit']:
            return V,dict(accepted=True,attempts=attempts,last=candidate)
    return v,dict(accepted=False,attempts=attempts,last=initial)


def perform(t,base,x,v,workers,first):
    require(1<=workers<=8 and parallel.DEPTH==6,'Full six-step layout')
    parallel._layout(t,x,v)
    direction=log.SchurView(t)
    with parallel._single_thread(),parallel._arena(t,6,workers,initialize,
                        (Path(base),parallel._signature(t))) as (pool,blocks,size):
        print('full log direction',size,workers,flush=True)
        step=parallel.deep.backward(pool,direction,blocks,x,v)
        count=parallel._parity(t,blocks,6,direction.block)
        print('serial parity',count,flush=True)
        output,report=search(t,x,v,step,first)
        del step
    return output,dict(workers=workers,bytes=size,parity=count,**report)


def project(base,root,workers):
    old=read(parent.PUBLIC)
    parent.verify(old)
    nested.verify(read(nested.PUBLIC))
    stamp=signature()
    child=read(REG)['child']
    require(child==next(i for i,v in enumerate(old['children']) if not v['passed'] and v['steps']==0)==4,
            'First frozen failed continuation with no accepted update')
    t,start,seed,reg=init.source(base,root,child,'A' if workers else 'B')
    path=root/'sweep717'
    with init.six.d5.model.installed(t,'both'),tp.terminal(t),np.errstate(all='raise',under='ignore'):
        t.s=start.copy()
        v,header=init.initial(t,seed,reg,init.folder(root,child))
        del seed
        original=read(root/'runs670'/f'child{child}'/'registration.json')
        require(header==original['initial'] and header['first']['limit']==old['children'][child]['maximum']
                and header['report']['converged'],'Identical signed initial array, not a local replacement')
        h=dict(id=717,source=stamp,initial=parent.canonical(header),controls=init.src._array_sha(*v))
        info=path/'step.json'
        file=path/'controls.npz'
        if workers and not path.exists():
            write_json(private_directory(path)/'registration.json',h)
        require(read(path/'registration.json')==h,'Same starting tree')
        if workers and not info.exists():
            x,v=t.init(6,v)
            w,r=perform(t,base,x,v,workers,header['first'])
            with file.open('xb') as f:
                np.savez(f,*w)
            write_json(info,dict(**r,sha=digest(file)))
        if workers:
            r=read(info)
            require(digest(file)==r['sha'],'Saved candidate')
            print('accepted',r['accepted'],'last',r['last'],flush=True)
            return None
        del v
        r=read(info)
        require(digest(file)==r['sha'],'Frozen search result')
        with np.load(file,allow_pickle=False) as f:
            w=[f['arr_'+str(i)] for i in range(7)]
        x,w=t.init(6,w)
        parallel._layout(t,x,w)
        require(r['last']==t.measure(x,w),'Exact original end residual')
        signed=parent.solve.guard.verify(t,x,w)
        passed=parent.six.review.check_pair(signed,4,parent.six.EDGES)
        require(signed[0]['limit']==r['last']['limit'],'Original signed condition replay')
        receipt=dict(edition='B',step=digest(info),checks=signed,passed=passed)
        if not (path/'review.json').exists():
            write_json(path/'review.json',receipt)
        require(receipt==read(path/'review.json'),'Unchanged full signed audit')
        output={k:a for k,a in r.items() if k!='sha'}
        result=dict(id=717,source=stamp,**output,first=header['first'],passed=passed,
                    edges=sum(z['branches'] for z in signed),limit=max(z['limit'] for z in signed),
                    failed=sorted({k for z in signed for k in (*z['bad'],*z['failed'])}))
    verify(result)
    return result


def verify(data):
    plan=read(REG)
    ref=read(parent.PUBLIC)
    require(plan['id']==data['id']==717 and plan['child']==4 and plan['depth']==6 and plan['steps']==1 and
            plan['backtrack']==10 and plan['tol']==1.e-8 and data['source']==signature() and
            data['first']['limit']==ref['children'][4]['maximum'] and
            data['edges']==2*599184 and 1<=data['workers']<=8 and data['bytes']>0 and data['parity']==12,
            'Whole first direction from unchanged #670')
    trials=data['attempts']
    start=data['first']
    require(1<=len(trials)<=11 and [x['alpha'] for x in trials]==[2.**(-i) for i in range(len(trials))]
            and not any(z.get('merit',np.inf)<start['merit'] for z in trials[:-1]),
            'First accepted or complete blocked search')
    last=data['last']
    if data['accepted']:
        require(last['merit']<start['merit'] and trials[-1]==dict(alpha=trials[-1]['alpha'],**last),
                'Strict original merit descent')
    else:
        require(last==start and len(trials)==11 and trials[-1].get('merit',np.inf)>=start['merit'],
                'No silently accepted step')
    for x in (start,last):
        require(len(x['raw'])==len(x['score'])==7 and x['limit']==max(*x['raw'],*x['score'])
                and np.isfinite(x['limit']),'Every original layer')
    require(data['limit']>=last['limit'] and (not data['passed'] or
            (not data['failed'] and data['limit']<=plan['tol'])),'Separate numerical and economic checks')
    return parent.canonical(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--workers',type=int,choices=range(1,9))
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both roots')
    if args.workers:
        require(args.private and not args.publish,'First step separately from B')
        project(args.base,args.private,args.workers)
    else:
        data=project(args.base,args.private,None) if args.private else None
        if args.publish:
            require(data is not None,'Private review')
            if not PUBLIC.exists():
                write_json(PUBLIC,data)
        result=read(PUBLIC)
        if data is not None:
            require(data==result,'Exact replay')
        print('B replay' if data else 'Portable',verify(result))
