"""#719. Project proposed holdings before passing the state to each child."""
from pathlib import Path
import argparse
import numpy as np

from . import dispatch_descent_release as old, live_limits
from .record import ROOT,read,write_json,digest,fingerprints,require,private_directory

REG=ROOT/'references/lc_evidence_dispatch_feasible_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_feasible_20261228.json'
FILES=list(dict.fromkeys([*old.FILES,old.PUBLIC,*live_limits.FILES,REG,Path(__file__).resolve()]))
init,parallel=old.init,old.parallel


def signature():
    return old.parent.canonical(fingerprints(FILES))


def bounded(u,n,limit):
    pair=u[:,n:n+2]
    h=np.column_stack((pair,-pair.sum(1)))
    over=np.max(abs(h),axis=1)>limit
    if over.any():
        fixed,_=live_limits.project(h[over],limit)
        pair[over]=fixed[:,:2]
    require(np.isfinite(pair).all() and np.max(abs(np.c_[pair,-pair.sum(1)]))<=limit+1.e-12,
            'Clearing and feasible dynamic holdings')
    return int((abs(h).max(1)>limit+1.e-8).sum())


def trial(t,x,v,step,alpha):
    xx,vv,edits=[x[0]],[],[]
    for j,(g,H) in enumerate(step):
        u=v[j]+alpha*g+np.einsum('nas,ns->na',H,xx[-1]-x[j])
        vv.append(u)
        if j<6:
            edits.append(bounded(u,t.m.npositive,t.volume))
            a=t.allocation(xx[-1],u)
            require(np.max(abs(a['h']))<=t.volume+1.e-12 and abs(a['h'].sum(1)).max()<1.e-12,
                    'Actual positions before original transition')
            xx.append(t.move(xx[-1],a).reshape(-1,t.ns))
    return xx,vv,edits


def sweep(t,x,v,base,ref,root,n):
    parallel._layout(t,x,v)
    direction=old.log.SchurView(t)
    with parallel._single_thread(),parallel._arena(t,6,n,old.initialize,
                   (Path(base),parallel._signature(t))) as (pool,blocks,size):
        print('full projected trial',size,n,flush=True)
        step=parallel.deep.backward(pool,direction,blocks,x,v)
        count=parallel._parity(t,blocks,6,direction.block)
        alpha=ref['attempts'][-1]['alpha']
        X,V=t.trial(x,v,step,alpha)
        require(t.measure(X,V)==ref['last'],'Unchanged unprojected step')
        with np.load(root/'sweep717'/'controls.npz',allow_pickle=False) as controls:
            for j,a in enumerate(V):
                np.testing.assert_array_equal(a,controls['arr_'+str(j)])
        del X,V
        print('reference step identical',count,flush=True)
        tests=[]
        result=v
        for i in range(11):
            a=2.**(-i)
            try:
                X,V,edits=trial(t,x,v,step,a)
                value=t.measure(X,V)
            except (ArithmeticError,RuntimeWarning,ValueError) as e:
                tests.append(dict(alpha=a,error=type(e).__name__))
                continue
            tests.append(dict(alpha=a,edits=edits,**value))
            print(a,edits,value['limit'],flush=True)
            if value['merit']<ref['first']['merit']:
                result=V
                break
        del step
    return result,dict(id=719,source=signature(),workers=n,parity=count,attempts=tests,
                       decreased=result is not v,first=ref['first'],unprojected=ref['last'])


def project(base,root,workers):
    ref=read(old.PUBLIC)
    old.verify(ref)
    require(ref['accepted'] and not ref['passed'],'Original #717 trial')
    folder=root/'step719'
    stamp=signature()
    t,start,seed,reg=init.source(base,root,4,'A' if workers else 'B')
    with init.six.d5.model.installed(t,'both'),old.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        t.s=start.copy()
        v,h=init.initial(t,seed,reg,init.folder(root,4))
        del seed
        prior=read(root/'sweep717'/'registration.json')
        require(prior==dict(id=717,source=old.signature(),initial=old.parent.canonical(h),
                            controls=init.src._array_sha(*v)),'Original log direction input')
        plan=dict(id=719,source=stamp,seed=prior['controls'])
        if workers and not folder.exists():
            write_json(private_directory(folder)/'start.json',plan)
        require(read(folder/'start.json')==plan,'Same opening')
        path=folder/'controls.npz'
        if workers:
            require(not path.exists(),'One signed attempt only')
            x,v=t.init(6,v)
            V,data=sweep(t,x,v,base,ref,root,workers)
            require(signature()==stamp,'Frozen source')
            with path.open('xb') as f:
                np.savez(f,*V)
            write_json(folder/'trial.json',dict(result=data,sha=digest(path)))
            return
        del v
        a=read(folder/'trial.json')
        data=a['result']
        require(digest(path)==a['sha'],'Unmodified trial')
        with np.load(path,allow_pickle=False) as f:
            v=[f['arr_'+str(j)] for j in range(7)]
        x,v=t.init(6,v)
        m=t.measure(x,v)
        require(m==(data['first'] if not data['decreased'] else
                {k:data['attempts'][-1][k] for k in m}),'Independent residual replay')
        for j in range(6):
            z=t.allocation(x[j],v[j])
            require(abs(z['h']).max()<=t.volume+1.e-12 and abs(z['h'].sum(1)).max()<1.e-12,
                    'Projected step at every dynamic node')
        check=dict(edition='B',trial=digest(folder/'trial.json'),residual=m)
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',check)
        require(read(folder/'review.json')==check,'Matched independent replay')
    verify(data)
    return data


def verify(data):
    p=read(REG)
    r=read(old.PUBLIC)
    old.verify(r)
    require(p['id']==data['id']==719 and data['source']==signature() and
            (p['child'],p['depth'],p['backtrack'],p['tol'])==(4,6,10,1.e-8) and
            data['first']==r['first'] and data['unprojected']==r['last'] and
            data['parity']==12 and 1<=data['workers']<=8,'Fixed projected experiment')
    trials=data['attempts']
    require(1<=len(trials)<=11 and (data['decreased'] or len(trials)==11),'Complete search')
    for i,v in enumerate(trials):
        require(v['alpha']==2.**(-i) and (v.get('merit',np.inf)<r['first']['merit'])==
                (data['decreased'] and i==len(trials)-1),'First strict decrease')
        if 'error' not in v:
            require(len(v['edits'])==6 and all(type(a) is int and 0<=a<=8**j for j,a in enumerate(v['edits']))
                    and len(v['raw'])==len(v['score'])==7 and v['limit']==max(*v['raw'],*v['score'])
                    and np.isfinite([v['merit'],v['limit']]).all(),'Every projected layer')
    return old.parent.canonical(data)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--private',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,9))
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    require(bool(args.base)==bool(args.private),'Both roots')
    if args.workers:
        require(args.private and not args.publish,'Independent review')
        project(args.base,args.private,args.workers)
    else:
        data=project(args.base,args.private,None) if args.private else None
        if args.publish:
            require(data is not None,'Private residual replay')
            if not PUBLIC.exists():
                write_json(PUBLIC,data)
        result=read(PUBLIC)
        if data is not None:
            require(data==result,'Exact replay')
        print(verify(result))
