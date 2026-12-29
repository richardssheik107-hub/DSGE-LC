"""#735. Conditional local responses on signed #607 roots; no updated policy."""
from datetime import datetime
from pathlib import Path
import argparse

import numpy as np

from . import (dispatch_dated_inputs as inputs, dispatch_model as model,
               dispatch_local_parameters as par, dispatch_local_observables as obs,
               dispatch_tangent as tangent, dispatch_joint_trace as trace)
from .record import ROOT, read, write_json, require, fingerprints, digest, private_directory
from .dispatch_renew_release import canonical

REG=ROOT/'references/lc_evidence_dispatch_local_screen_20261229.json'
SPEC=read(REG)
FILES=list(dict.fromkeys([*inputs.FILES,*model.FILES,*par.FILES,*obs.FILES,*tangent.FILES,
                          *trace.FILES,trace.PUBLIC,Path(__file__).with_name('dispatch_renew_release.py'),
                          Path(__file__).resolve(),REG]))
DAYS=inputs.DAYS
PILOT=('2024-08','2025-08','2025-11','2026-03')
STEPS=(.001,.0005)
NAMES=par.NAMES
TOL=1.e-8


def signature():
    require(tuple(SPEC['names'])==NAMES and tuple(SPEC['step'])==STEPS and SPEC['id']==735,
            'Eight pre-registered log-parameter directions')
    return canonical(fingerprints(FILES))


def high(seq):
    return float(max(abs(a).max() for a in seq))


def archive(t,x,v,j,reference):
    require(t.measure(x,v)['limit']<=TOL and np.array_equal(t.s,x[0][0]), 'Certified D start')
    truth=obs.observables(t,x,v,j)
    column=4+trace.FIELDS.index('planned_prev')
    np.testing.assert_allclose(truth,np.column_stack((reference[:,:4],np.log(reference[:,column]))),
                               atol=1.e-12,rtol=0.)
    r=tangent.residual(t,x,v)
    require(max(high(r.eq),high(r.transition))<=TOL,'Original leaf and transitions')
    return truth


def propagate(t,opening,v):
    path=[opening[None].copy()]
    for i,b in enumerate(v[:-1]):
        z=t.allocation(path[i],b)
        path.append(t.move(path[i],z).reshape(-1,t.ns))
    return path


def trial(t,x,v,j,name,step):
    with par.shift(t,name,step,x[0][0]) as root:
        r=tangent.residual(t,x,v)
        pinned=obs.observables(t,x,v,j)
        rolled=obs.observables(t,propagate(t,root,v),v,j)
        return root,r,pinned,rolled


def directions(t,x,v,j):
    columns,opening,items=[],[],[]
    for name in NAMES:
        for h in STEPS:
            plus,minus=(trial(t,x,v,j,name,s) for s in (h,-h))
            d=tangent.central(plus[1],minus[1],h)
            columns.append(d)
            opening.append((plus[0]-minus[0])/(2.*h))
            items.append(dict(parameter=name,h=h,eq=high(d.eq),transition=high(d.transition),
                              pinned=((plus[2]-minus[2])/(2.*h)).mean(0).tolist(),
                              fixed_controls=((plus[3]-minus[3])/(2.*h)).mean(0).tolist()))
    zero=tangent.Residual(*[[np.zeros_like(a) for a in axes] for axes in columns[0]])
    for ix,variables in enumerate(((0,23),(1,))):
        root=np.zeros(t.ns)
        root[list(variables)]=1.
        opening.append(root)
        columns.append(zero)
        items.append(dict(state=ix,h=1.e-6))
    return columns,np.array(opening),items


def moved(data,change,h):
    return [a+h*b for a,b in zip(data,change,strict=True)]


def extrapolate(t,x,v,j,dx,dv,faces,name,h):
    X,V=moved(x,dx,h),moved(v,dv,h)
    with par.shift(t,name,h,x[0][0]) as s:
        X[0]=s[None,:]
        changes=obs.faces(t,X,V)
        require(set(faces)==set(changes),'No dropped constraints')
        switches={k:int((a!=changes[k]).sum()) for k,a in faces.items()
                  if not np.array_equal(a,changes[k])}
        r=tangent.residual(t,X,V)
        return obs.observables(t,X,V,j), switches,max(high(r.eq),high(r.transition))


def one(t,x,v,j,reference):
    baseline=archive(t,x,v,j,reference)
    faces=obs.faces(t,x,v)
    cols,roots,items=directions(t,x,v,j)
    baseline_parameters=par.values(t)
    solutions=tangent.solve(t,x,v,cols,roots)
    for i,(d,opening,item,(dx,dv)) in enumerate(zip(cols,roots,items,solutions,strict=True)):
        gap=tangent.check(t,x,v,d,dx,dv,opening)['limit']
        item.update(linear=gap,max_state=high(dx),max_control=high(dv))
        h=item['h']
        if i>=16:
            plus,minus=[obs.observables(t,moved(x,dx,a),moved(v,dv,a),j) for a in (h,-h)]
        else:
            up,down=(extrapolate(t,x,v,j,dx,dv,faces,item['parameter'],a) for a in (h,-h))
            plus,minus=up[0],down[0]
            item.update(up=up[1],down=down[1],up_residual=up[2],down_residual=down[2],
                        one_sided_gap=float(np.max(abs((plus-2*baseline+minus)/h))))
        item['total']=((plus-minus)/(2.*h)).mean(0).tolist()
    require(par.values(t)==baseline_parameters and np.array_equal(archive(t,x,v,j,reference),baseline),
            'Tree, opening and response unchanged')
    return dict(values=baseline_parameters,items=items,passed=max(z['linear'] for z in items)<=TOL)


def validate(r):
    if 'error' in r:
        require(set(r)=={'error','passed'} and type(r['error']) is str and r['passed'] is False,
                'Numerical exception retained')
        return
    require(tuple(r['values'])==NAMES and len(r['items'])==18 and
            min(r['values'].values())>0. and all(np.isfinite(list(r['values'].values()))),
            'Eight calibrated directions, two steps and two opening controls')
    for i,z in enumerate(r['items']):
        require(np.shape(z['total'])==(5,) and np.isfinite(z['total']).all() and
                np.isfinite([z['linear'],z['max_state'],z['max_control']]).all()
                and min(z['linear'],z['max_state'],z['max_control'])>=0.,'Finite derivative')
        if i>=16:
            require(z['state']==i-16 and z['h']==1.e-6, 'Two nuisance directions')
            continue
        require(z['parameter']==NAMES[i//2] and z['h']==STEPS[i%2] and
                all(np.shape(z[k])==(5,) and np.isfinite(z[k]).all() for k in ('pinned','fixed_controls'))
                and all(np.isfinite(z[k]) and z[k]>=0. for k in
                        ('eq','transition','one_sided_gap','up_residual','down_residual'))
                and all(type(a) is int and 0<a<=(4096 if k.startswith('leaf_') else 585)
                        for side in ('up','down') for k,a in z[side].items()),'Registered response fields')
    require(r['passed'] is (max(z['linear'] for z in r['items'])<=TOL),'Implicit residual cutoff')


def run(base,root,out,lane,action):
    require(not out.resolve().is_relative_to(ROOT) and (action!='pilot' or lane==0),'Local storage and pilot')
    code=signature()
    verified=action=='verify'
    pilot=action=='pilot'
    lane_dir=out/f'lane{lane}'
    if not pilot:
        summary=read(out/'lane0'/'pilot.json')
        require(summary['source']==code and summary['passed'] and
                summary['items']==[digest(out/'lane0'/(d+'.json')) for d in PILOT],'Pilot first')
    _,panels=trace.load(root)
    stream=inputs.stream(base,root,'B' if verified else 'A',lane,8)
    hashes=[]
    passed=True
    for day,k,j,t,(x,v),seal,ratio,key in stream:
        if pilot and day not in PILOT:
            continue
        require(lane==k and day==(PILOT if pilot else DAYS)[len(hashes)],'Consecutive fixed roster')
        ref=panels['both_i1_near'][DAYS.index(day)][k*8**j:(k+1)*8**j]
        path=lane_dir/(day+'.json')
        head=dict(id=735,source=code,opening=seal)
        with model.installed(t,'both'), np.errstate(all='raise',under='ignore'):
            t.s=x[0][0].copy()
            if not path.exists() and not verified:
                try:
                    result=one(t,x,v,j,ref)
                except (np.linalg.LinAlgError,FloatingPointError,OverflowError) as e:
                    result=dict(error=type(e).__name__,passed=False)
                validate(result)
                if not lane_dir.exists():
                    private_directory(lane_dir)
                write_json(path,dict(head,result=result))
            record=read(path)
            require(record==dict(head,result=record['result']),'Identical opening and source')
            r=record['result']
            validate(r)
            if verified:
                archive(t,x,v,j,ref)
                if 'values' in r:
                    require(r['values']==par.values(t),'Same B parameters')
        hashes.append(digest(path))
        passed &= r['passed']
        print(datetime.now().isoformat(timespec='seconds'),lane,day,action,r['passed'],
              max((z['linear'] for z in r.get('items',[])),default=None),
              sum(bool(z.get('up') or z.get('down')) for z in r.get('items',[])),flush=True)
    require(len(hashes)==(4 if pilot else 22) and code==signature(),'Complete stable version')
    data=dict(id=735,source=code,lane=lane,passed=passed,items=hashes)
    tag='pilot' if pilot else ('review' if verified else 'index')
    if verified:
        require(data==read(lane_dir/'index.json'),'Same controls and signed derivatives')
        data.update(original=digest(lane_dir/'index.json'),edition='B')
    path=lane_dir/(tag+'.json')
    if not path.exists():
        write_json(path,data)
    require(read(path)==data,'Identical lane')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','root','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    p.add_argument('--action',choices=['pilot','run','verify'],required=True)
    run(**vars(p.parse_args()))
