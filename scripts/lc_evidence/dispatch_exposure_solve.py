"""#714. D openings and controls under the pre-comparison high nearby allowance."""
from pathlib import Path
import argparse
import numpy as np
from . import live_tree as _factory
from . import (dispatch_dated_inputs as inputs, dispatch_model as model, dispatch_exposure_rule as rule,
               dispatch_exposure_correct as correction, dispatch_exposure_audit as testing)
from .record import ROOT, read, write_json, require, digest, fingerprints, private_directory

REG=ROOT/'references/lc_evidence_dispatch_exposure_20261228.json'
FILES=list(dict.fromkeys([*inputs.FILES,*model.FILES,*rule.FILES,*correction.FILES,*testing.FILES,
                          REG,Path(__file__).resolve()]))
DAYS=inputs.DAYS
TOL=1.e-8


def head(stamp,seal,limits):
    return dict(id=714,original=seal,limits=limits,sha256_lf=stamp)


def load(folder,sha):
    file=folder/'final.npz'
    require(digest(file)==sha,'Unmodified candidate')
    with np.load(file,allow_pickle=False) as f:
        X,V=[[f[k+str(i)] for i in range(5)] for k in ('x','v')]
    for layers,width in ((X,27),(V,32)):
        require(all(a.shape==(8**i,width) and np.isfinite(a).all() for i,a in enumerate(layers)),
                'Every exposure layer')
    return X,V


def validate(t,x,X,V,key,trace):
    np.testing.assert_array_equal(X[0],x[0])
    require(1<=len(trace)<=19 and trace[0]['alpha']==0. and
            all(b['merit']<a['merit'] and b['alpha'] in [2.**(-i) for i in range(11)]
                for a,b in zip(trace[:-1],trace[1:],strict=True)),'All accepted steps')
    status=t.measure(X,V)
    require(all(trace[-1][k]==v for k,v in status.items()),'Original residuals')
    checks=testing.audit(t,X,V,key)
    return checks,bool(checks['passed'] and status['limit']<=TOL)


def receipt(folder,row):
    return dict(edition='B',trial=digest(folder/'trial.json'),registration=digest(folder/'registration.json'),
                passed=row['passed'])


def process(folder,header,t,x,v,key,verify):
    t.s=x[0][0].copy()
    require(t.unit==t.var/(t.m.c0.spot*t.m.c0.q),'Unchanged price normalization')
    fixed=[np.array(a,copy=True) for a in (t.h,t.center,t.policy)]
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'Identical history and bound change')
    path=folder/'trial.json'
    if not verify and not path.exists():
        try:
            X,V,trace,stop=correction.correct(t,x,v)
            checks,passed=validate(t,x,X,V,key,trace)
        except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError,ValueError) as exc:
            row=dict(passed=False,error=type(exc).__name__,detail=str(exc)[:300])
        else:
            file=folder/'final.npz'
            with file.open('xb') as f:
                np.savez(f,**{p+str(i):a for p,layers in (('x',X),('v',V)) for i,a in enumerate(layers)})
            row=dict(passed=passed,trace=trace,stop=stop,sha=digest(file),checks=checks)
        write_json(path,row)
    row=read(path)
    if verify:
        if 'error' in row:
            require(row['passed'] is False,'No acceptance from an exception')
        else:
            X,V=load(folder,row['sha'])
            require(row['trace'][0]==dict(alpha=0.,**t.measure(x,v)),'D seed with changed allowance')
            checks,passed=validate(t,x,X,V,key,row['trace'])
            require(row['checks']==checks and row['passed']==passed,'Reproduce the whole signed check')
        b=folder/'review.json'
        verdict=receipt(folder,row)
        if not b.exists():
            write_json(b,verdict)
        require(read(b)==verdict,'Exact B review')
    for a,b in zip(fixed,(t.h,t.center,t.policy),strict=True):
        np.testing.assert_array_equal(a,b)
    return row


def run(base,root,lane,action):
    place=private_directory(root/'runs714'/f'lane{lane}')
    require(place.resolve()==root.resolve()/'runs714'/f'lane{lane}','Dedicated exposure archive')
    verify=action=='verify'
    stamp=fingerprints(FILES)
    items=[]
    for d,k,j,t,(x,v),seal,r,key in inputs.stream(base,root,'B' if verify else 'A',lane,8):
        require(k==lane and d==DAYS[len(items)],'Every registered opening')
        with model.installed(t,'both'),rule.installed(t) as limits,np.errstate(all='raise',under='ignore'):
            row=process(place/d,head(stamp,seal,limits),t,x,v,key,verify)
        items.append(digest(place/d/('review.json' if verify else 'trial.json')))
        print(action,lane,len(items),row['passed'],row.get('stop'),row.get('checks',{}).get('limit'),
              row.get('detail',''),flush=True)
    require(len(items)==22 and stamp==fingerprints(FILES),'Whole unchanged lane')
    data=dict(id=714,lane=lane,records=items,edition='B' if verify else 'A')
    index=place/('review.json' if verify else 'index.json')
    if not index.exists():
        write_json(index,data)
    require(read(index)==data,'Sealed lane')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('base','root'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--lane',type=int,choices=range(8),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(cli.parse_args()))
