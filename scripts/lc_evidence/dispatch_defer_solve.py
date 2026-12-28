"""#659. Signed A solution and independent B review of every conditional forest."""
import argparse
from pathlib import Path
import time
import numpy as np
from . import (dispatch_defer_problem as model, dispatch_defer_derivative as derivative,
               dispatch_defer_edges as edges, dispatch_defer_faces as faces)
from .record import ROOT, digest, read, write_json, require, fingerprints, private_directory

FILES=list(dict.fromkeys([*model.FILES,*derivative.FILES,*edges.FILES,*faces.FILES,Path(__file__).resolve()]))
inputs=model.inputs
RULE=model.PLAN['rule']
PARTS=8
TOL=1.e-8
peak,combine=edges.peak,edges.combine


def limit(k):
    return min(TOL,edges.screen.ck.threshold({'defer_reversal':'transition','defer_clock':'transition',
                                              'defer_off_stage':'transition'}.get(k,k)))


def check_trace(trace,depth):
    require(1<=len(trace)<=19 and trace[0]['alpha']==0.,'Initial and all accepted updates')
    last=None
    for v in trace:
        raw,scaled=(np.asarray(v[k]) for k in ('raw','score'))
        require(raw.shape==scaled.shape==(1+depth,) and np.isfinite([raw,scaled]).all()
                and min(*raw,*scaled)>=0 and max(*raw,*scaled)==v['limit']
                and max(raw)<=v['merit']<=v['limit'],'All levels measured')
        if last is not None:
            require(v['alpha'] in [2.**(-j) for j in range(11)] and v['merit']<last
                    and previous>TOL*.01,'Registered backtrack and stopping')
        last,previous=v['merit'],v['limit']


def origin(problem,x,v,j):
    """Check zero move before Newton. All inherited inputs, including stock titles."""
    X,V=problem.init(4-j,problem.seed)
    worst=0.
    for i,(a,b) in enumerate(zip(X,V,strict=True)):
        baseline=problem.inner.allocation(x[j+i],v[j+i])
        z=problem.allocation(a,b)
        worst=max(worst,peak(a[:,:27]-x[j+i],b[:,:32]-v[j+i],*(z[k]-q for k,q in baseline.items())))
    require(worst<=1.e-11,'Zero face nests the signed parent')
    return dict(nested=worst,first=problem.measure(X,V))


def save(folder,X,V):
    path=folder/'tree.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**{k+str(i):a for k,items in (('x',X),('v',V)) for i,a in enumerate(items)})
    return digest(path)


def load(folder,sha,depth):
    path=folder/'tree.npz'
    require(digest(path)==sha,'Signed conditional tree')
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==(depth+1)*2,'All nodes and controls')
        result=[[f[k+str(i)] for i in range(depth+1)] for k in ('x','v')]
    model.blocks._layout(*result)
    return result


def attempt(problem,folder,depth):
    start=time.monotonic()
    problem.trace=[]
    try:
        with np.errstate(all='raise',under='ignore'):
            X,V=problem.correct(depth,problem.seed)
    except (ArithmeticError,np.linalg.LinAlgError,RuntimeWarning) as e:
        data=dict(error=type(e).__name__,detail=str(e)[:220])
    else:
        data=dict(sha=save(folder,X,V))
    write_json(folder/'trial.json',dict(data,trace=problem.trace,seconds=time.monotonic()-start))


def inspect(problem,folder,head):
    depth=4-head['parent']['layer']
    trial=read(folder/'trial.json')
    check_trace(trial['trace'],depth)
    require(dict(alpha=0.,**head['first'])==trial['trace'][0] and ('sha' in trial)!=('error' in trial),
            'Exact starting point and one outcome')
    report=dict(trial=digest(folder/'trial.json'),source=digest(folder/'registration.json'))
    if 'error' in trial:
        return dict(report,passed=False,error=trial['error'])
    X,V=load(folder,trial['sha'],depth)
    require(np.array_equal(X[0],problem.start),'Fixed surprise state')
    status=problem.measure(X,V)
    require(status=={k:v for k,v in trial['trace'][-1].items() if k!='alpha'},'Same saved residual')
    maxima,minima,branches=edges.audit(problem,X,V)
    other,strict,counts=faces.audit(problem,X,V)
    combine(maxima,other)
    combine(minima,strict,True)
    require(counts['terminal_nodes']==4*branches['leaves']==16384 and
            counts['nodes']==4*(branches['parents']+branches['leaves'])-2*branches['roots'],
            'Complete boundary and terminal census')
    for i,(a,b) in enumerate(zip(X,V,strict=True)):
        z=problem.allocation(a,b)
        combine(maxima,{'booked_delivery':peak(z['physical_delivery']-z['ds']-z['due']
                                              -z['backlog']+z['defer'])})
    # Repeat the independent derivative reconstruction on both collateral extremes
    # using sixteen explicitly re-created children for each inherited state.
    binding=[]
    for initial in (problem.lower,X[0]):
        z=problem.allocation(initial,V[0])
        y=problem.m.successors(initial,z).reshape(-1,27)
        y=np.column_stack((y,np.repeat(z['defer'],16)))
        f=problem.allocation(y,np.repeat(V[1],2,axis=0))
        g,checks=derivative.audit(problem.inner,initial,z,f)
        combine(maxima,checks)
        binding.append({k:int(a.sum()) for k,a in derivative.faces(problem.m,initial,z,g).items()})
    require(binding[0]==binding[1] and sum(binding[0].values())==len(X[0]),'Every option face')
    failed={k:v for k,v in maxima.items() if v>limit(k)}
    bad={k:v for k,v in minima.items() if v<=0.}
    ok=not failed and not bad and status['limit']<=TOL
    return dict(report,passed=bool(ok),maxima=maxima,minima=minima,failed=failed,bad=bad,
                branches=branches,counts=counts,choice=binding[0],limit=status['limit'])


def receipt(folder,header):
    require(read(folder/'registration.json')==header,'Exact forest identity')
    trial=read(folder/'trial.json')
    check_trace(trial['trace'],4-header['parent']['layer'])
    audit=read(folder/'audit.json')
    require(audit['trial']==digest(folder/'trial.json') and audit['source']==digest(folder/'registration.json')
            and read(folder/'review.json')==dict(edition='B',audit=digest(folder/'audit.json'),
            passed=audit['passed']) and (('sha' not in trial and not audit['passed']) or
            ('sha' in trial and digest(folder/'tree.npz')==trial['sha'])),'Signed audit and candidate')
    return audit


def run(base,root,lane,action):
    require(action in ('run','verify') and lane in range(PARTS) and model.PLAN['id']==659
            and not root.resolve().is_relative_to(ROOT),'Private registered lane')
    verify=action=='verify'
    stamp=fingerprints(FILES)
    output=root/'runs659'/f'lane{lane}'
    require(output.resolve()==root.resolve()/'runs659'/f'lane{lane}','Dedicated archive')
    records=[]
    for d,k,j,t,(x,v),seal in inputs.generate(base,root,RULE,'B' if verify else 'A',lane,PARTS):
        require(k==lane and d==inputs.market.DATES[len(records)],'All target dates in order')
        folder=output/d
        require(folder.resolve()==output.resolve()/d,'Private case')
        with model.model.installed(t,'both'):
            problem=model.Forest(t,x,v,j)
            head=dict(id=659,parent=seal,sha256_lf=stamp,**origin(problem,x,v,j))
            if not verify and not folder.exists():
                write_json(private_directory(folder)/'registration.json',head)
            require(read(folder/'registration.json')==head,'Paired A/B instance')
            if not verify and not (folder/'trial.json').exists():
                attempt(problem,folder,4-j)
            audit=inspect(problem,folder,head)
            if not verify and not (folder/'audit.json').exists():
                write_json(folder/'audit.json',audit)
            require(audit==read(folder/'audit.json'),'Independent tree and accounting replay')
            if verify:
                if not (folder/'review.json').exists():
                    write_json(folder/'review.json',dict(edition='B',audit=digest(folder/'audit.json'),
                                                       passed=audit['passed']))
                receipt(folder,head)
        records.append(digest(folder/'audit.json'))
        print('review' if verify else 'solved',lane,len(records),audit['passed'],
              audit.get('limit'),audit.get('choice'),list(audit.get('failed',{})),list(audit.get('bad',{})),flush=True)
    require(len(records)==22 and stamp==fingerprints(FILES),'All 22 cases on frozen source')
    index=dict(id=659,lane=lane,sha256_lf=stamp,records=records)
    path=output/'index.json'
    if not verify and not path.exists():
        write_json(path,index)
    require(read(path)==index,'Complete immutable lane')
    if verify:
        file=output/'review.json'
        review=dict(index=digest(path),receipts=[digest(output/d/'review.json') for d in inputs.market.DATES])
        if not file.exists():
            write_json(file,review)
        require(read(file)==review,'Signed lane')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','root'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--lane',type=int,choices=range(PARTS),required=True)
    parser.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(parser.parse_args()))
