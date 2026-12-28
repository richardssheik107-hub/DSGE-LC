"""#699. Independent lanes for a preannounced production-rate adjustment."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_dated_archive as archive, dispatch_dated_audit as audit, dispatch_dated_inputs as inputs)
from .record import ROOT, read, write_json, require, fingerprints, private_directory,digest

REG=ROOT/'references/lc_evidence_dispatch_dated_20261228.json'
FILES=list(dict.fromkeys([*inputs.FILES,*audit.FILES,*archive.FILES,REG,Path(__file__).resolve()]))
DEPTH=4
DAYS=inputs.DAYS


def head(stamp,seal,r):
    return dict(id=699,sha256_lf=stamp,original=seal,calendar=r)


def process(folder,registration,t,x,v,key,j,r,verify):
    tree=audit.tree.Dated(t,j,audit.cost.schedule(r))
    t.s=x[0][0].copy()
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',registration)
    require(read(folder/'registration.json')==registration,'Exact paired opening')
    result=folder/'trial.json'
    if not result.exists() and not verify:
        try:
            X,V,trace=tree.correct(x[0],v)
        except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as exc:
            row=dict(passed=False,error=type(exc).__name__,trace=[],checks=None)
        else:
            checks=audit.verify(t,X,V,key,j,r)
            row=dict(passed=checks['passed'],trace=trace,checks=checks,sha=archive.save(folder,X,V))
        write_json(result,row)
    trial=read(result)
    if verify:
        if 'error' in trial:
            require(not trial['passed'] and trial['checks'] is None,'Retained numerical exception')
        else:
            X,V=archive.load(folder,trial['sha'])
            np.testing.assert_array_equal(X[0],x[0])
            initial=tree._init(x[0],v)
            require(trial['trace'][0]==dict(alpha=0.,**tree.measure(*initial)) and
                    all(b['merit']<a['merit'] for a,b in zip(trial['trace'][:-1],trial['trace'][1:],strict=True)),
                    'Same D control guess with dated transitions and descending merit')
            if r==1.:
                for one,two in zip([*x,*v],[*X,*V],strict=True):
                    np.testing.assert_allclose(one,two,rtol=0.,atol=1.e-10)
            checks=audit.verify(t,X,V,key,j,r)
            require(checks==trial['checks'] and trial['passed']==checks['passed'] and
                    checks['signs'][0]['limit']==trial['trace'][-1]['limit'],'Independent B sign checks')
        record=folder/'review.json'
        if not record.exists():
            write_json(record,dict(edition='B',registration=digest(folder/'registration.json'),
                                  trial=digest(result),passed=trial['passed']))
        archive.review(folder,registration)
    return trial


def run(base,root,lane,action):
    require(lane in range(8) and action in ('run','verify') and not root.resolve().is_relative_to(ROOT)
            and read(REG)['id']==699,'Original eight-lane experiment')
    path=root/'runs699'/f'lane{lane}'
    require(path.resolve()==root.resolve()/'runs699'/path.name,'Private archive location')
    verify=action=='verify'
    stamp=fingerprints(FILES)
    records=[]
    for day,k,j,t,(x,v),seal,r,key in inputs.stream(base,root,'B' if verify else 'A',lane,8):
        require(k==lane and day==DAYS[len(records)],'All dates in order')
        with audit.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            trial=process(path/day,head(stamp,seal,r),t,x,v,key,j,r,verify)
        records.append(digest(path/day/('review.json' if verify else 'trial.json')))
        checks=trial['checks']
        print(action,k,len(records),trial['passed'],checks['limit'] if checks else trial['error'],
              [*checks['failed'],*checks['bad']] if checks else [],flush=True)
    require(len(records)==22 and stamp==fingerprints(FILES),'Complete unchanged lane')
    output=path/('review.json' if verify else 'index.json')
    row=dict(id=699,lane=lane,records=records,edition='B' if verify else 'A')
    if not output.exists():
        write_json(output,row)
    require(read(output)==row,'Same completed lane')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','root'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    p.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(p.parse_args()))
