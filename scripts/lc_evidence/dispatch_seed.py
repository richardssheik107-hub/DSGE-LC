"""#623. Renew #618 from a distinct initialization, holding its d4 root fixed."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_roll as roll
from .record import ROOT, fingerprints, read, digest, require, write_json, private_directory

REG=ROOT/'references/lc_evidence_dispatch_seed_20261227.json'
P=read(REG)
FILES=[*roll.FILES,REG,Path(__file__).resolve()]


def start(t,x,v):
    t.s=x[0][0].copy()
    X,V=t.init(5,v)
    require(len(X)==len(V)==6 and len(x)==len(v)==5,'One new leaf')
    for a,b in zip(v,V[:5],strict=True):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(x,X[:5],strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0.)
    return V


def tops(folder,row):
    layers=[]
    for z in row['children']:
        p=folder/f"child{z['child']}"
        r=p/'result.json'
        q=p/'tree.npz'
        require(digest(r)==z['sha'] and digest(q)==read(r)['sha'],'Signed comparison')
        with np.load(q,allow_pickle=False) as a:
            layers.append(a['v0'])
    result=np.vstack(layers)
    require(result.shape==(8,32) and np.isfinite(result).all(),'Eight finite controls')
    return result


def difference(a,b,first,second):
    result=dict(standard=a['stage'],alternate=b['stage'])
    require(a['source']==b['source'] and a['four']==b['four'] and a['five']==b['five'],
            'Unchanged opening and signed positive controls')
    if a['complete'] and b['complete']:
        result['controls']=float(abs(tops(first,a)-tops(second,b)).max())
        for key in ('raw_rows','scaled_rows'):
            u,v=[np.array([i[key] for i in z['renewed']]) for z in (a,b)]
            require(u.shape==v.shape==(2,32) and np.isfinite([u,v]).all(),'Both full rows')
            result[key]=float(abs(u-v).max())
    return result


def run(base,root,arm,action):
    verify=action=='verify'
    require(not root.resolve().is_relative_to(ROOT) and not root.resolve().is_relative_to(base.resolve())
            and arm in P['arms'] and P['pair']==0 and P['rule']==roll.PLAN['regime'],
            'Registered private rerun')
    stamp=fingerprints(FILES)
    t,source,days,origin=roll.obtain(base,root,arm,0,'B' if verify else 'A')
    signed=root/'runs618'/arm/'pair0'
    idx=read(signed/'index.json')
    entries=idx.pop('entries')
    require(idx==dict(id=618,arm=arm,pair=0,origin=origin,sha256_lf=fingerprints(roll.FILES))
            and read(signed/'review.json')==roll.solver.certify(signed,idx,entries)
            and [z['day'] for z in entries]==days and len(days)==P['positions'],
            'Matched signed #618 renewal')
    dest=root/'runs623'/arm
    require(dest.resolve()==root.resolve()/'runs623'/arm,'Dedicated private output')
    header=dict(id=623,arm=arm,sha256_lf=stamp,source=digest(signed/'review.json'))
    if not verify and not dest.exists():
        write_json(private_directory(dest)/'registration.json',header)
    require(read(dest/'registration.json')==header,'One program')
    results=[]
    for pos,day in enumerate(days):
        key,x,v,long,seals=source(pos)
        ref=signed/day/'audit.json'
        require(digest(ref)==entries[pos]['sha'] and long is not None,'Signed predecessor')
        original=read(ref)
        case=dest/day
        require(case.resolve()==dest.resolve()/day,'Private trial')
        with roll.depth.model.installed(t,arm):
            if not verify:
                warm=start(t,x,v)
                for k in range(8):
                    target=case/f'child{k}'
                    require(target.resolve()==case.resolve()/f'child{k}','Private successor')
                    if not (target/'result.json').exists():
                        roll.solve_child(t,target,x[1][k],warm,k)
            # Always forbid the standard solver from generating a missing child.
            record=roll.node(t,case,key,x,v,long,seals,True)
        path=case/'audit.json'
        if not verify and not path.exists():
            write_json(path,record)
        require(read(path)==record,'Recomputed trials and full signed roots')
        comparison=difference(original,record,ref.parent,case)
        results.append(dict(day=day,passed=record['stage']=='consistent',sha=digest(path),
                            **comparison))
        print('checked',arm,action,pos,comparison,flush=True)
    require(stamp==fingerprints(FILES),'Stable program')
    if not verify and not (dest/'index.json').exists():
        write_json(dest/'index.json',dict(header,entries=results))
    check=roll.solver.certify(dest,header,results)
    if verify:
        if not (dest/'review.json').exists():
            write_json(dest/'review.json',check)
        require(read(dest/'review.json')==check,'Archive B agrees')
    print('complete',arm,action,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','root'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',choices=P['arms'],required=True)
    p.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(p.parse_args()))
