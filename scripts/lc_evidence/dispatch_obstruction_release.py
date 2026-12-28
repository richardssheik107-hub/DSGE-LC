"""#718. Location of the two large dynamic errors on the full #717 iterate."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_descent_release as prior
from .record import ROOT, read, write_json, require, fingerprints, digest

REG=ROOT/'references/lc_evidence_dispatch_obstruction_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_obstruction_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]))
init=prior.init
risk=prior.parent.solve.guard.screen.risk


def signature():
    return prior.parent.canonical(fingerprints(FILES))


def block(t,x,v,j,expected):
    raw,score,excess=[],[],[]
    for start in range(0,len(x[j]),80):
        s=slice(start,start+80)
        sub=slice(8*start,8*(start+80))
        z=t.allocation(x[j][s],v[j][s])
        f=t.allocation(x[j+1][sub],v[j+1][sub])
        a=t.equations(x[j][s],z,f,False)
        b=t.equations(x[j][s],z,f,True)
        prices=risk.src.values(t.m,z,f)
        eq,_=risk.intervals(z['h'],prices,z['forward'],t.volume,t.unit)
        np.testing.assert_allclose(eq,a[:,10:13],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(eq/np.array([t.m.c0.spot,t.m.c0.q,t.m.c0.q]),
                                   b[:,10:13],atol=1.e-10,rtol=0.)
        raw.append(abs(a))
        score.append(abs(b))
        excess.append(np.maximum(0.,abs(z['h'])-t.volume))
    a,b,e=map(np.concatenate,(raw,score,excess))
    require(a.shape==b.shape==(8**j,32) and e.shape==(8**j,3) and
            abs(a.max()-expected['raw'][j])<=1.e-10 and abs(b.max()-expected['score'][j])<=1.e-10,
            'Replay every layer maximum')
    return a,b,e


def classify(A,B,prev):
    require(len(prev)==8*len(A[0]),'Successor cluster size')
    f=(prev[:,9]>.1).reshape(-1,8).any(1)
    a,b,e=B
    bad=b.max(1)>.1
    over=e.max(1)>1.e-8
    p=b[:,10:13].max(1)>.1
    return dict(prior_affected=int(f.sum()),large=int(bad.sum()),over=int(over.sum()),
                large_prior=int((bad&f).sum()),large_box=int((bad&over).sum()),
                large_position_rows=int(p.sum()),position_inside=int((p&~over).sum()))


def stats(cell):
    a,b,e=cell
    return dict(raw=a.max(0).tolist(),scaled=b.max(0).tolist(),excess=e.max(0).tolist(),
                breaches=(e>1.e-8).sum(0).tolist(),finance=int((a[:,9]>.1).sum()))


def project(base,root):
    stamp=signature()
    ref=read(prior.PUBLIC)
    prior.verify(ref)
    folder=root/'sweep717'
    r=read(folder/'step.json')
    require(r['sha']==digest(folder/'controls.npz') and
            read(folder/'review.json')['step']==digest(folder/'step.json') and
            r['last']==ref['last'] and ref['accepted'],'Same accepted update')
    t,start,seed,reg=init.source(base,root,4,'B')
    with init.six.d5.model.installed(t,'both'),init.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        t.s=start.copy()
        v,h=init.initial(t,seed,reg,init.folder(root,4))
        require(read(folder/'registration.json')==dict(id=717,source=prior.signature(),
                initial=prior.parent.canonical(h),controls=init.src._array_sha(*v)),
                'Same underlying states, control arrays and seed')
        old={}
        for name in ('first','last'):
            if name=='last':
                with np.load(folder/'controls.npz',allow_pickle=False) as data:
                    v=[data['arr_'+str(i)] for i in range(7)]
            x,v=t.init(6,v)
            old[name]={j:block(t,x,v,j,ref[name]) for j in (4,5)}
            del x,v
    data=dict(id=718,source=stamp,
              layers={name:{str(j):stats(c) for j,c in items.items()} for name,items in old.items()},
              overlap=classify(old['first'][4],old['last'][4],old['first'][5][0]))
    verify(data)
    return data


def verify(data):
    reg=read(REG)
    ref=read(prior.PUBLIC)
    prior.verify(ref)
    require(data['id']==reg['id']==718 and data['source']==signature() and
            (reg['rows'],reg['threshold'],reg['tol'])==(32,.1,1.e-8),'Full fixed diagnostic')
    for name in ('first','last'):
        for j in (4,5):
            c=data['layers'][name][str(j)]
            require(len(c['breaches'])==len(c['excess'])==3 and 0<=c['finance']<=8**j and
                    all(0<=v<=8**j for v in c['breaches']) and
                    all(len(c[k])==32 and min(c[k])>=0. and
                        abs(max(c[k])-ref[name][m][j])<=1.e-10 for k,m in
                        (('raw','raw'),('scaled','score'))),'Native layer replay')
    u=data['overlap']
    require(all(type(v) is int and 0<=v<=4096 for v in u.values()) and
            u['large_prior']<=min(u['large'],u['prior_affected']) and
            u['large_box']<=min(u['large'],u['over']) and
            u['position_inside']<=u['large_position_rows']<=u['large'],'Cross classification')
    return prior.parent.canonical(data)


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
