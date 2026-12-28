"""#713. Increase depth around a fixed problematic parent with all its siblings."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_spliced_release as splice
from .record import ROOT, read, require, write_json, fingerprints, private_directory, digest

REG=ROOT/'references/lc_evidence_dispatch_nested_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_nested_20261228.json'
FILES=list(dict.fromkeys([*splice.FILES,splice.PUBLIC,REG,Path(__file__).resolve()]))
old,init=splice.prev,splice.init
canonical=splice.census.canonical
array_hash=init.src._array_sha
DEPTHS=(2,3,4)
DIRECTIONS=('original','log')
CHILDREN=(4,5,6,7)


def signature():
    return canonical(fingerprints(FILES))


def nested(x,v,index,depth):
    require(len(x)==len(v)==7 and depth in DEPTHS and 0<=index<8**5,
            'Complete original history and registered depth')
    first=index//8**(depth-1)
    def copy(a):
        return [w[first*8**i:(first+1)*8**i].copy() for i,w in enumerate(a[6-depth:])]
    X,V=copy(x),copy(v)
    require(all(len(u)==len(w)==8**i for i,(u,w) in enumerate(zip(X,V,strict=True))) and
            np.array_equal(X[-2][index%8**(depth-1)],x[-2][index]),'Original peak and all siblings')
    return X,V


def select(t,x,v,ref):
    errors=[]
    for start in range(0,32768,128):
        i=slice(start,start+128)
        child=slice(start*8,(start+128)*8)
        z=t.allocation(x[5][i],v[5][i])
        later=t.allocation(x[6][child],v[6][child])
        errors.append(t.equations(x[5][i],z,later,False)[:,9])
    f=np.concatenate(errors)
    ix=int(np.argmax(abs(f)))
    require(abs(f[ix]-ref['f_peak_signed'])<1.e-11 and np.sum(abs(f)>.1)==ref['f_over']>0,
            'Same financial peak as #692 and #693')
    return {d:nested(x,v,ix,d) for d in DEPTHS}


def solve(t,x,v,method):
    direction=t if method=='original' else old.Direction(t)
    status=t.measure(x,v)
    trace=[dict(alpha=0.,**status)]
    reason='cap'
    for _ in range(18):
        if status['limit']<=1.e-10:
            break
        try:
            step=direction.eliminate(x,v)
        except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError) as exc:
            reason=type(exc).__name__
            break
        for j in range(11):
            alpha=2.**(-j)
            try:
                X,V=t.trial(x,v,step,alpha)
                trial=t.measure(X,V)
            except (ArithmeticError,ValueError,RuntimeWarning):
                continue
            if trial['merit']<status['merit']:
                x,v,status=X,V,trial
                trace.append(dict(alpha=alpha,**trial))
                print(method,len(v)-1,len(trace)-1,alpha,status['limit'],flush=True)
                break
        else:
            reason='backtrack'
            break
    if status['limit']<=1.e-10:
        reason='internal'
    return v,dict(trace=trace,stop=reason)


def one(t,root,k,d,x,v,method,stamp,run):
    path=root/'blocks713'/f'child{k}'/f'{d}_{method}'
    reg=dict(id=713,source=stamp,child=k,depth=d,method=method,arrays=array_hash(*x,*v))
    controls=path/'solution.npz'
    record=path/'trace.json'
    if run and not path.exists():
        write_json(private_directory(path)/'registration.json',reg)
        w,data=solve(t,x,v,method)
        with controls.open('xb') as f:
            np.savez(f,*w)
        write_json(record,dict(**data,sha=digest(controls),header=digest(path/'registration.json')))
    data=read(record)
    require(reg==read(path/'registration.json') and data['header']==digest(path/'registration.json') and
            array_hash(*x,*v)==reg['arrays'] and data['sha']==digest(controls),'Freeze initial and final controls')
    with np.load(controls,allow_pickle=False) as f:
        V=[f['arr_'+str(i)] for i in range(d+1)]
    X=[x[0]]
    for i,w in enumerate(V):
        require(w.shape==v[i].shape and np.isfinite(w).all(),'Complete retained controls')
        if i<d:
            X.append(t.move(X[i],t.allocation(X[i],w)).reshape(-1,27))
    trace=data['trace']
    require(trace[0]==dict(alpha=0.,**t.measure(x,v)) and
            all(b['merit']<a['merit'] and b['alpha'] in [2.**(-j) for j in range(11)]
                for a,b in zip(trace[:-1],trace[1:],strict=True)),'Original merit descent')
    report=old.blocks.check(t,X,V)
    require(abs(report['limit']-trace[-1]['limit'])<1.e-11,'Replay all branches and original rows')
    return dict(initial=trace[0]['limit'],stop=data['stop'],steps=[z['alpha'] for z in trace[1:]],
                final=report,meets=report['limit']<=1.e-8)


def audit(base,root,children,run):
    stamp=signature()
    ref=read(splice.census.PUBLIC)
    t,x,v,parent=init.src.prepare(base,root,'B')
    output=[]
    with init.six.d5.model.installed(t,'both'),init.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        for k in children:
            state,seed,token=init.src.child(x,v,k)
            t.s=state.copy()
            reg=dict(parent=parent,child=token,sha256_lf=fingerprints(init.FILES))
            b,h=init.initial(t,seed,reg,init.folder(root,k))
            require(h['report']['converged'] and h['first']['limit']==ref['children'][k]['initial'],
                    'Restore original local initialization')
            X,V=t.init(6,b)
            pairs=select(t,X,V,ref['children'][k])
            del X,V,b
            for d,(xx,vv) in pairs.items():
                row=dict(child=k,depth=d)
                for mode in DIRECTIONS:
                    row[mode]=one(t,root,k,d,xx,vv,mode,stamp,run)
                    print('checked',k,d,mode,row[mode]['final']['limit'],flush=True)
                output.append(row)
    return dict(id=713,source=stamp,tests=output)


def verify(data):
    plan=read(REG)
    ref=read(splice.census.PUBLIC)
    require(plan['id']==data['id']==713 and plan['children']==list(CHILDREN) and
            plan['directions']==list(DIRECTIONS) and plan['depths']==list(DEPTHS) and
            [plan[k] for k in ('iterations','backtrack','internal','tol')]==[18,10,1.e-10,1.e-8] and
            signature()==data['source'] and ref['source']==splice.census.signature() and
            [k for k,x in enumerate(ref['children']) if x['f_over']]==list(CHILDREN) and
            [(x['child'],x['depth']) for x in data['tests']]==[(k,d) for k in CHILDREN for d in DEPTHS],
            'Registered histories and depths')
    for x in data['tests']:
        require(x['original']['initial']==x['log']['initial'] and
                x['log']['initial']+1.e-11>=ref['children'][x['child']]['peaks']['F'],'Same worst case')
        for key in DIRECTIONS:
            z=x[key]
            f=z['final']
            require(len(z['steps'])<=18 and all(a in [2.**(-j) for j in range(11)] for a in z['steps'])
                    and 0<=f['limit'] and (f['limit']<=1.e-8)==z['meets'] and
                    (f['limit']<=1.e-10)==(z['stop']=='internal') and
                    0<=f['bound']<=8**x['depth'] and np.isfinite([f['limit'],f['leaf_min'],f['dynamic_min']]).all(),
                    'Complete nested block outcome')
    return canonical(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--children',nargs='+',type=int,choices=CHILDREN)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both roots')
    if args.children:
        require(args.private and not args.publish and len(set(args.children))==len(args.children),'Run only')
        audit(args.base,args.private,args.children,True)
    else:
        data=audit(args.base,args.private,CHILDREN,False) if args.private else None
        if args.publish:
            require(data is not None,'Full private replay')
            verify(data)
            if not PUBLIC.exists():
                write_json(PUBLIC,data)
        out=read(PUBLIC)
        if data is not None:
            require(data==out,'Exact replay')
        print('Private replay' if data else 'Portable',verify(out))
