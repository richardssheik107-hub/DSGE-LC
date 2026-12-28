"""#676. Do the observed price and volume bands intersect storage optimality?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_carry_inputs as inputs, dispatch_carry_lp as lp, dispatch_carry_bands as bands,
               dispatch_carry_bounds as analytic)
from .record import ROOT, read, require, write_json, fingerprints, digest, private_directory

REG=ROOT/'references/lc_evidence_dispatch_carry_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_carry_20261228.json'
FILES=list(dict.fromkeys([*inputs.FILES,*lp.FILES,*bands.FILES,*analytic.FILES,REG,Path(__file__).resolve()]))
orders=inputs.orders
advance=inputs.advance
titles=inputs.titles
ARMS=titles.ARMS
QUOTES=('spot','both')
GROUPS=dict(all=22,build=11)
COUNTS=('base','ok','high','low')


def signature():
    return advance.hash_object(fingerprints(FILES))


def window(truth,key):
    return np.ones(len(truth),bool) if key=='all' else truth[:,2]>advance.EPS


def score(rows,flag):
    selected=[r for r,b in zip(rows,flag,strict=True) if b]
    out=orders.earlier.summary([{k:r[k] for k in COUNTS} for r in selected])
    mass=np.mean([r['base'].mean() for r in selected])
    avg=np.mean([r['distance'].mean() for r in selected])
    out['mean_distance']=round(float(avg/mass),7) if mass else None
    return out


def validate(row,n):
    require(set(row)=={*COUNTS,'mean_distance'},'Registered screening fields')
    for k in COUNTS:
        case,all_branches,mass=row[k]
        require(type(case) is type(all_branches) is int and 0<=all_branches<=case<=n
                and 0.<=mass<=1. and all_branches/n-.00051<=mass<=case/n+.00051,
                'Support and probability bounds')
    require(abs(sum(row[k][2] for k in COUNTS[1:])-row['base'][2])<=.0021
            and all((np.asarray(row[k])<=row['base']).all() for k in COUNTS[1:]),
            'Positive and negative gradient exclusions')
    v=row['mean_distance']
    require((v is None and row['base'][0]==0) or (row['base'][0]>0 and type(v) is float and
            np.isfinite(v) and v>=0.),'Distance conditional on base mass only')


def save(root,archive,body):
    folder=root/'joint676'
    path=folder/'panel.npz'
    data={f'{a}_{i}_{k}':v for a,seq in archive.items() for i,r in enumerate(seq) for k,v in r.items()}
    if not folder.exists():
        with (private_directory(folder)/'panel.npz').open('xb') as f:
            np.savez_compressed(f,**data)
        write_json(folder/'summary.json',dict(digest=digest(path),report=body))
    require(read(folder/'summary.json')==dict(digest=digest(path),report=body),'Preserve original sources')
    with np.load(path,allow_pickle=False) as z:
        require(set(data)==set(z.files),'All supply and storage fields')
        for k,v in data.items():
            np.testing.assert_array_equal(z[k],v)


def load(root):
    path=root/'joint676/panel.npz'
    require(read(path.parent/'summary.json')==dict(digest=digest(path),report=read(PUBLIC)),
            'Signed affine terms')
    data={a:[{} for i in range(22)] for a in ARMS}
    with np.load(path,allow_pickle=False) as z:
        for key in z.files:
            a,i,k=key.split('_',2)
            data[a][int(i)][k]=z[key]
    return data


def project(base,root):
    stamp=signature()
    orders.verify(read(orders.PUBLIC))
    ledgers=titles.panel(root)
    truth,_=advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    archive,worst=inputs.gather(base,root,ledgers)
    count=0
    panels={}
    for a in ARMS:
        panels[a]={}
        results={}
        for test in QUOTES:
            seq=[]
            for i,(z,y,terms) in enumerate(zip(ledgers[a],truth,archive[a],strict=True)):
                rows=bands.rows(z,y,a,terms,test=='both')
                r=analytic.bounds(rows)
                for k in orders.sample(i,len(z)):
                    expected=lp.verify({key:v[k] for key,v in rows.items()})
                    require(expected==r['ok'][k],'Independent linear feasibility')
                    count+=1
                if test=='spot':
                    require(np.all(r['base']),'All original booked cases are physically feasible')
                else:
                    require(np.all(~r['ok']|results['spot'][i]['ok']),'Nesting under a fixed quote')
                seq.append(r)
            results[test]=seq
            panels[a][test]={key:score(seq,window(truth,key)) for key in GROUPS}
    body=dict(id=676,source=stamp,lp=count,worst=worst,panels=panels)
    verify(body)
    save(root,archive,body)
    return body


def verify(body):
    ref=read(orders.PUBLIC)
    orders.verify(ref)
    require(body['id']==read(REG)['id']==676 and body['source']==signature() and set(body['panels'])==set(ARMS)
            and 0<=body['worst']<=read(REG)['tol'] and body['lp']*3==2*ref['checked'],'All gradients and LPs')
    for a,d in body['panels'].items():
        require(set(d)==set(QUOTES) and all(set(d[z])==set(GROUPS) for z in QUOTES),'Complete arms')
        for key,n in GROUPS.items():
            u,v=(d[q][key] for q in QUOTES)
            for r in (u,v):
                validate(r,n)
            require(u['base']==ref['results'][a][key]['booked']['feasible']==[n,n,1.]
                    and (np.asarray(v['ok'])<=u['ok']).all()
                    and (np.asarray(v['base'])>=ref['results'][a][key]['booked']['quoted_feasible']).all(),
                    'Same bookings and nested price bounds')
    return advance.hash_object(body)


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
