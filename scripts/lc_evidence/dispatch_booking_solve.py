"""#703 and #705. Optimal receiving appointment and the fixed-reference counterfactual."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_booking_archive as archive, dispatch_booking_audit as audit,
               dispatch_dated_inputs as inputs, dispatch_booking_fixed as fixed, dispatch_model as model)
from .record import ROOT, read, write_json, require, fingerprints, private_directory,digest

REG={703:ROOT/'references/lc_evidence_dispatch_booking_20261228.json',705:ROOT/'references/lc_evidence_dispatch_appointment_20261228.json'}
FILES=list(dict.fromkeys([*inputs.FILES,*audit.FILES,*archive.FILES,*fixed.FILES,*REG.values(),Path(__file__).resolve()]))
DEPTH=4
DAYS=inputs.DAYS


def head(which,stamp,seal,j):
    return dict(id=which,sha256_lf=stamp,original=seal,layer=j)


def process(folder,registration,t,x,v,key,j,verify):
    control=registration['id']==705
    t.s=x[0][0].copy()
    tree=(fixed.Fixed if control else fixed.problem.Booking)(t,x,v,j)
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',registration)
    require(read(folder/'registration.json')==registration,'Exact booking tree input')
    result=folder/'trial.json'
    if not result.exists() and not verify:
        try:
            X,V=tree.correct()
        except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as exc:
            row=dict(passed=False,error=type(exc).__name__,trace=tree.trace,checks=None)
        else:
            checks=audit.verify(t,X,V,key,j,fixed=control)
            ok=bool(checks['passed'] and tree.trace[-1]['limit']<=1.e-8)
            row=dict(passed=ok,trace=tree.trace,checks=checks,sha=archive.save(folder,X,V,j))
        write_json(result,row)
    trial=read(result)
    if verify:
        if 'error' in trial:
            require(not trial['passed'] and trial['checks'] is None,'Retained numerical exception')
        else:
            X,V=archive.load(folder,trial['sha'],j)
            np.testing.assert_array_equal(X[0],x[0])
            initial=tree.init(DEPTH,tree.seed)
            require(trial['trace'][0]==dict(alpha=0.,**tree.measure(*initial)) and
                    all(b['merit']<a['merit'] for a,b in zip(trial['trace'][:-1],trial['trace'][1:],strict=True)),
                    'Original D controls plus assigned appointment seed, descending merit')
            status=tree.measure(X,V)
            require(all(v==trial['trace'][-1][k] for k,v in status.items()),'Saved original residuals')
            checks=audit.verify(t,X,V,key,j,fixed=control)
            require(checks==trial['checks'] and trial['passed']==bool(checks['passed'] and status['limit']<=1.e-8),
                    'Independent B booking checks')
        archive.sign(folder,registration,j)
    return trial


def run(base,root,lane,action,which):
    require(lane in range(8) and action in ('run','verify') and not root.resolve().is_relative_to(ROOT)
            and read(REG[which])['id']==which,'Original eight-lane experiment')
    path=root/f'runs{which}'/f'lane{lane}'
    require(path.resolve()==root.resolve()/f'runs{which}'/path.name,'Private archive location')
    verify=action=='verify'
    stamp=fingerprints(FILES)
    records=[]
    for day,k,j,t,(x,v),seal,r,key in inputs.stream(base,root,'B' if verify else 'A',lane,8):
        require(k==lane and day==DAYS[len(records)],'All dates in order')
        with model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            trial=process(path/day,head(which,stamp,seal,j),t,x,v,key,j,verify)
        records.append(digest(path/day/('review.json' if verify else 'trial.json')))
        checks=trial['checks']
        print(action,k,len(records),trial['passed'],checks['limit'] if checks else trial['error'],
              [*checks['failed'],*checks['bad']] if checks else [],flush=True)
    require(len(records)==22 and stamp==fingerprints(FILES),'Complete unchanged lane')
    output=path/('review.json' if verify else 'index.json')
    row=dict(id=which,lane=lane,records=records,edition='B' if verify else 'A')
    if not output.exists():
        write_json(output,row)
    require(read(output)==row,'Same completed lane')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','root'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    p.add_argument('--action',choices=('run','verify'),required=True)
    p.add_argument('--which',type=int,choices=tuple(REG),required=True)
    run(**vars(p.parse_args()))
