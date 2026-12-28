"""#696. Rebuild all large financial blocks, then measure the untouched equations."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_log_release as prev
from .record import ROOT, require, read, write_json, fingerprints, digest, private_directory

REG=ROOT/'references/lc_evidence_dispatch_spliced_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_spliced_20261228.json'
FILES=list(dict.fromkeys([*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve()]))
init=prev.init
census=prev.source
P=prev.blocks.P


def signature():
    return census.canonical(fingerprints(FILES))


def addresses(t,x,v,r):
    gaps=[]
    for start in range(0,len(x[5]),128):
        s=slice(start,start+128)
        f=slice(start*8,(start+128)*8)
        z=t.allocation(x[5][s],v[5][s])
        later=t.allocation(x[6][f],v[6][f])
        gaps.append(t.equations(x[5][s],z,later,False)[:,9])
    rf=np.concatenate(gaps)
    ix=np.flatnonzero(abs(rf)>.1)
    require(len(rf)==r['nodes']==32768 and len(ix)==r['f_over']>0 and
            np.isfinite(rf).all() and abs(max(abs(rf))-r['peaks']['F'])<1.e-11,
            'Original entire F census')
    return ix,(8*ix[:,None]+np.arange(8)).ravel()


def correct(t,x,v):
    require(P['iterations']==18 and P['backtrack']==10 and P['internal']==1.e-10,'Original search controls')
    direction=prev.Direction(t)
    status=t.measure(x,v)
    trace=[dict(alpha=0.,**status)]
    reason='cap'
    for i in range(18):
        if status['limit']<=P['internal']:
            reason='internal'
            break
        try:
            step=direction.eliminate(x,v)
        except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as exc:
            reason=type(exc).__name__
            break
        for j in range(11):
            alpha=2.**(-j)
            try:
                a,b=t.trial(x,v,step,alpha)
                trial=t.measure(a,b)
            except (ArithmeticError,ValueError,RuntimeWarning):
                continue
            if trial['merit']<status['merit']:
                x,v,status=a,b,trial
                trace.append(dict(alpha=alpha,**trial))
                print('local',i+1,alpha,status['limit'],flush=True)
                break
        else:
            reason='backtrack'
            break
        del step
    if status['limit']<=P['internal']:
        reason='internal'
    return v,dict(stop=reason,trace=trace)


def replay(t,x,v,ix,leaves,place,stamp):
    xx=[x[5][ix],x[6][leaves]]
    vv=[v[5][ix],v[6][leaves]]
    reg=dict(source=stamp,original=init.src._array_sha(ix,leaves,*xx,*vv))
    file=place/'changes.npz'
    record=place/'local.json'
    if not place.exists():
        write_json(private_directory(place)/'registration.json',reg)
    require(read(place/'registration.json')==reg,'Identical parents, children and source code')
    if not record.exists():
        values,report=correct(t,xx,vv)
        with file.open('xb') as f:
            np.savez(f,parent=values[0],children=values[1])
        write_json(record,dict(**report,content=digest(file),registration=digest(place/'registration.json')))
    r=read(record)
    require(digest(file)==r['content'] and digest(place/'registration.json')==r['registration'],
            'Bound local solution')
    with np.load(file,allow_pickle=False) as data:
        p,q=data['parent'],data['children']
    tr=r['trace']
    require(1<=len(tr)<=19 and tr[0]==dict(alpha=0.,**t.measure(xx,vv)) and
            all(b['merit']<a['merit'] and b['alpha'] in [2.**(-j) for j in range(11)]
                for a,b in zip(tr[:-1],tr[1:],strict=True)) and
            p.shape==vv[0].shape and q.shape==vv[1].shape,'Original merit and full layout')
    state=t.move(xx[0],t.allocation(xx[0],p)).reshape(-1,27)
    last=prev.blocks.check(t,[xx[0],state],[p,q])
    require(abs(last['limit']-tr[-1]['limit'])<=1.e-11,'Re-evaluation of the local block')
    w=[*v[:5],v[5].copy(),v[6].copy()]
    w[5][ix],w[6][leaves]=p,q
    X,V=t.init(6,w)
    for j in range(6):
        np.testing.assert_array_equal(X[j],x[j])
    np.testing.assert_allclose(X[6][leaves],state,atol=1.e-11,rtol=0.)
    full=t.measure(X,V)
    return dict(parents=len(ix),steps=[a['alpha'] for a in tr[1:]],stop=r['stop'],
                old=tr[0]['limit'],local=last,full=full)


def project(base,root):
    stamp=signature()
    prev.verify(read(prev.PUBLIC))
    earlier=read(census.PUBLIC)
    t,x,v,parent=init.src.prepare(base,root,'B')
    output=[]
    with init.six.d5.model.installed(t,'both'),init.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        for k in read(REG)['children']:
            state,seed,token=init.src.child(x,v,k)
            t.s=state.copy()
            reg=dict(parent=parent,child=token,sha256_lf=fingerprints(init.FILES))
            b,h=init.initial(t,seed,reg,init.folder(root,k))
            require(h['report']['converged'] and h['first']['limit']==earlier['children'][k]['initial'],
                    'Restore the same initial conditions')
            states,controls=t.init(6,b)
            ix,leaves=addresses(t,states,controls,earlier['children'][k])
            print('parents',k,len(ix),flush=True)
            row=replay(t,states,controls,ix,leaves,root/'blocks696'/f'child{k}',stamp)
            print('after',k,row['stop'],row['full'],flush=True)
            output.append(dict(child=k,**row))
            del states,controls,b
    body=dict(id=696,source=stamp,children=output)
    verify(body)
    return body


def verify(body):
    prev.verify(read(prev.PUBLIC))
    old=read(census.PUBLIC)
    require(body['id']==read(REG)['id']==696 and body['source']==signature() and
            [x['child'] for x in body['children']]==[i for i,r in enumerate(old['children']) if r['f_over']]
            ==read(REG)['children'] and read(REG)['threshold']==.1,'All flagged openings')
    for row in body['children']:
        n=row['parents']
        f=row['full']
        l=row['local']
        require(n==old['children'][row['child']]['f_over'] and len(row['steps'])<=18 and
                all(a in [2.**(-j) for j in range(11)] for a in row['steps']) and
                row['old']>.1 and 0<=l['limit'] and (row['stop']=='internal')==(l['limit']<=1.e-10)
                and 0<=l['bound']<=8*n and np.isfinite([l['dynamic_min'],l['leaf_min']]).all(),
                'Recheck original local rows and borrowing slack')
        require(len(f['raw'])==len(f['score'])==7 and f['limit']==max(*f['raw'],*f['score'])
                and np.isfinite(f['limit']) and min(*f['raw'],*f['score'])>=0.,
                'Whole-tree diagnostic, no economic sign-off')
    return census.canonical(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
