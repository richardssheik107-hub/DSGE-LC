"""Pilot paths generated endogenously by the expanded-support candidate, no state resets."""
import argparse
from pathlib import Path

import numpy as np

from . import wealth_stock as ws, ratio_paths as paths
from .record import (VERIFY,read,write_json,private_directory,require,digest,check_hashes,fingerprints)

OUT = VERIFY/'lc_evidence_candidate_paths_20261225.json'
FILES = list(dict.fromkeys([*ws.FILES,ws.OUT,*paths.FILES,Path(__file__).resolve()]))
PLAN = dict(seed=202612250287,months=240,original=21,fresh=2,s=4,labels=ws.PLAN['labels'],
            initial='Anchor; one targeted old tape and two new independent tapes shared by label',
            tolerance=ws.aug.ii.TOL)


def tape():
    rng = np.random.default_rng(PLAN['seed'])
    return np.vstack([paths.jp.tape('long')[PLAN['original']],rng.integers(0,16,size=(2,240))])


def run(base,old,root,bank,out,l):
    d = out/l
    private_directory(d)
    c = next(c for c in ws.validate(read(ws.OUT))['cases'] if c['label']==l)
    file = bank/l/'rule.npz'
    _,m,f,sha = ws.rp.series(base,old,root,4,l)
    require(c['file']==digest(file) and c['policy']==sha and ws.rp.ft.tables(f)==c['ratio']
            and np.array_equal(m.prob,np.full(16,1./16)),'Frozen series')
    with np.load(file,allow_pickle=False) as z:
        P,beta = z['proj'],z['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Frozen(type(f)):
        def __init__(self):
            self.__dict__.update(vars(f))

        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            a = ws.rp.gp.basis(z[:,:-1]@P)
            if only_price:
                v += a@beta[:,4:5]
            else:
                v[:,:m.npositive] += a@beta
            return v

    rule = Frozen()
    draw = tape()
    x = np.tile(m.base,(3,1))
    x[:,:4] += m.eps[draw[:,0]]*m.p.shock_scales
    rows = []
    for t in range(240):
        z,y,r = ws.aug.fr.inh.pb.ja.evaluate(m,rule,x)
        if t==0:
            cols = list(r[0]['raw'])
        require(all(list(v['raw'])==cols for v in r),'Same raw checks')
        raw = np.array([list(v['raw'].values()) for v in r])
        a = {k:np.array([v[k] for v in r]) for k in ('peak','floor','settlement')}
        np.testing.assert_array_equal(np.abs(raw).max(1),a['peak'])
        rows.append(dict(state=x,children=y,raw=raw,**a,
                         **{k:z[k] for k in ('spot','forward','q','inv','physical','planned','c')}))
        if (t+1)%30==0:
            print(l,t+1,float(a['peak'].max()),flush=True)
        if t<239:
            x = y[np.arange(3),draw[:,t+1]]
    data = {k:np.stack([r[k] for r in rows],axis=1) for k in rows[0]}
    require(all(np.isfinite(a).all() for a in data.values()) and c['file']==digest(file),'Finite and fixed')
    dest = d/'paths.npz'
    with dest.open('xb') as stream:
        np.savez_compressed(stream,columns=cols,tape=draw,**data)
    flags = ws.aug.ii.flags(data)
    write_json(d/'audit.json',dict(sha256_lf=fingerprints(FILES),label=l,policy=c['file'],
               file=digest(dest),failed=flags.sum(1).tolist(),peak=data['peak'].max(1).tolist(),
               cash=data['settlement'].max(1).tolist(),floor=data['floor'].min(1).tolist(),
               first=[int(np.argmax(a)) if a.any() else None for a in flags]))


def validate(v):
    check_hashes(v,FILES)
    b = ws.validate(read(ws.OUT))
    require(v['plan']==PLAN,'Plan')
    for c,r in zip(v['cases'],b['cases'],strict=True):
        check_hashes(c,FILES)
        require(c['policy']==r['file'] and c['label']==r['label'] and len(c['failed'])==3,'Rule')
        for n,t,p,f,s in zip(*[c[k] for k in ['failed','first','peak','floor','cash']],strict=True):
            require(0<=n<=240 and (n==0)==(t is None)==(p<=1.e-8 and f>0 and s<=1.e-12),'Tolerance')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','bank','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--label',choices=PLAN['labels'])
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.label:
        run(a.base,a.old,a.root,a.bank,a.out,a.label)
    else:
        v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                     cases=[read(a.out/l/'audit.json') for l in PLAN['labels']]))
        write_json(a.out/'audit.json',v)
        if a.publish:
            write_json(OUT,v)
