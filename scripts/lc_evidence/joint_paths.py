"""Frozen policy check over fresh paired paths. Per-block checkpoints outside the repository."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_audit as audit, stock_extension as ext
from .record import (digest, fingerprints, private_directory, read, require, write_json)

jp = audit.jp
ja = jp.ja
FILES = list(dict.fromkeys([*audit.FILES,*ext.FILES,Path(__file__).resolve()]))
DESIGNS = {'first':[16,120,202612250001],'long':[32,240,202612250002]}
PLAN = dict(designs=DESIGNS,factors=ja.FACTORS,alternatives=ja.LABELS,chunk=12,
            experiment='Same signs, own risky holdings at deterministic real anchor, no pointwise fixes',
            starts={'first':[20,36,60,76,92],'long':[20,36,60,76,92,116,132,148,164,180,196,212]},
            training=jp.PLAN,limit=1.e-8,settlement=1.e-12)
KEYS = ('spot forward q planned j c inv physical ds delivered earmarked client '
        'due adjustment adjust_deriv hurry consumption bond_price h').split()
AUX = 'expected_miss expected_stock discount_term surprise_std forecast premium basis floor peak settlement'.split()


def tape(design):
    n,T,seed = DESIGNS[design]
    require(n%16==0 and seed not in (ext.PLAN['seed'],jp.PLAN['seed'],ext.rep.PLAN['validation_seed']),
            'Separate history')
    return np.column_stack([np.tile(np.arange(16),n//16),np.random.default_rng(seed).integers(16,size=(n,T-1))])


def location(root,s,label,design):
    return root/'paths'/f's{s}_{label}'/design


def checked(folder,meta,first,x):
    path = folder/f't{first}.npz'
    sig = read(path.with_suffix('.json'))
    require(sig['input']==meta and sig['time']==first and sig['sha']==digest(path),'Invalid checkpoint')
    with np.load(path,allow_pickle=False) as b:
        np.testing.assert_array_equal(b['state'][0],x)
        return b['last'],sig


def run(base,old,root,s,label,design,resume=False):
    folder = location(root,s,label,design)
    if not resume or not folder.exists():
        private_directory(folder)
    require(not (folder/'audit.json').exists(),'Complete validation already exists')
    m,f,info = jp.load(base,old,root,s,label)
    lam = ja.LABELS[label]*np.sqrt(m.k*m.kI)
    require(lam==getattr(m,'link',0.) and m.kI>0,'Coefficient')
    n,T,_ = DESIGNS[design]
    draw = tape(design)
    x = np.tile(m.base,(n,1))
    x[:,:4] += m.eps[draw[:,0]]*m.p.shock_scales
    meta = dict(s=s,label=label,design=design,plan=PLAN,sha256_lf=fingerprints(FILES),
                k=m.k,kI=m.kI,interaction=lam,policy=info['policy'],correction=info['correction'],
                training_rows=info['sample'])
    idx = []
    for t0 in range(0,T,PLAN['chunk']):
        path = folder/f't{t0}.npz'
        if resume and path.with_suffix('.json').exists():
            x,check = checked(folder,meta,t0,x)
        else:
            items = []
            for t in range(t0,t0+PLAN['chunk']):
                z,y,rows = audit.evaluate(m,f,x)
                labels = list(rows[0]['raw'])
                require(all(list(r['raw'])==labels for r in rows),'Equation columns')
                raw = np.array([list(r['raw'].values()) for r in rows])
                require(np.isfinite(raw).all(),'Nonfinite equation')
                cols = {k:z[k] for k in KEYS}
                cols.update({k:np.array([r[k] for r in rows]) for k in AUX})
                cols.update(state=x,raw=raw,sign=draw[:,t],passed=np.array([ext.rep.passes(r) for r in rows]))
                items.append(cols)
                if t+1<T:
                    x = y[np.arange(n),draw[:,t+1]]
            data = {k:np.stack([u[k] for u in items]) for k in items[0]}
            with path.open('xb') as handle:
                np.savez_compressed(handle,**data,labels=labels,last=x)
            write_json(path.with_suffix('.json'),dict(input=meta,time=t0,sha=digest(path),
                       peak=float(data['peak'].max()),failures=int((~data['passed']).sum())))
            x,check = checked(folder,meta,t0,items[0]['state'])
        idx.append({k:v for k,v in check.items() if k!='input'})
        print(s,label,design,t0+PLAN['chunk'],check['peak'],check['failures'],flush=True)
    write_json(folder/'audit.json',dict(meta=meta,blocks=idx))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('base','old','root'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--s',type=int,required=True,choices=ja.FACTORS)
    p.add_argument('--label',choices=ja.LABELS,required=True)
    p.add_argument('--design',choices=DESIGNS,required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    run(a.base,a.old,a.root,a.s,a.label,a.design,a.resume)
