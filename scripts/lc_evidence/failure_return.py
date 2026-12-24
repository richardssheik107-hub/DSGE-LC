"""Replay every original failed state with a single expanded projection."""
import argparse
from pathlib import Path

import numpy as np

from . import wealth_stock as ws
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_failure_return_20261225.json'
OUT = VERIFY/'lc_evidence_failure_return_20261225.json'
fr = ws.aug.fr
FILES = [*ws.FILES,fr.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)


def run(base,old,root,source,bank,out,l):
    d = out/l
    private_directory(d)
    c = next(c for c in fr.validate(read(fr.OUT))['cases'] if c['label']==l)
    src = source/l/'replay.npz'
    meta = read(bank/l/'fit.json')
    check_hashes(meta,ws.FILES)
    _,m,f,sha = ws.rp.series(base,old,root,4,l)
    path = bank/l/'rule.npz'
    require(c['file']==digest(src) and c['policy']==sha==meta['policy'] and
            meta['file']==digest(path) and meta['label']==l and ws.rp.ft.tables(f)==meta['ratio'],
            'Aligned opening states and frozen coefficients')
    with np.load(src,allow_pickle=False) as z,np.load(path,allow_pickle=False) as fit:
        x,key = z['state'],z['key']
        P,beta = fit['proj'],fit['beta']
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
    with np.load(bank/l/'transfer.npz',allow_pickle=False) as b:
        cols,block = fr.evaluate(m,rule,b['state'][0].reshape(-1,27)[:16])
        require(cols==b['columns'].tolist(),'Raw conditions')
        for k,u in block.items():
            np.testing.assert_allclose(u,b[k][0,:16],rtol=0.,atol=1.e-13)
    cols,data = fr.evaluate(m,rule,x)
    require(all(np.isfinite(y).all() for y in data.values()) and len(x)==c['n'],'All failures')
    dest = d/'raw.npz'
    with dest.open('xb') as stream:
        np.savez_compressed(stream,key=key,columns=cols,**data)
    record = dict(label=l,sha256_lf=fingerprints(FILES),file=digest(dest),policy=meta['file'],
                  original=c['file'],control=digest(bank/l/'transfer.npz'),n=len(x),
                  failed=int(fr.inh.ii.flags(data).sum()),peak=float(data['peak'].max()),
                  cash=float(data['settlement'].max()),floor=float(data['floor'].min()))
    print(l,len(x),record['failed'],record['peak'],flush=True)
    write_json(d/'audit.json',record)


def validate(v):
    check_hashes(v,[*FILES,ws.OUT])
    a = ws.validate(read(ws.OUT))
    b = fr.validate(read(fr.OUT))
    require(v['plan']==PLAN and PLAN['limits']==fr.inh.ii.TOL,'Protocol')
    for i,j,k in zip(v['cases'],a['cases'],b['cases'],strict=True):
        check_hashes(i,FILES)
        require(i['label']==j['label']==k['label'] and i['policy']==j['file'] and
                i['control']==j['transfer']['file'] and i['original']==k['file']
                and 0<=i['failed']<=i['n']==k['n'],'Common frozen rule and replay')
        if i['failed']==0:
            require(i['peak']<=PLAN['limits']['residual'] and i['floor']>0.
                    and i['cash']<=PLAN['limits']['cash'],'Threshold')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','source','bank','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--label',choices=ws.PLAN['labels'])
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.label:
        run(a.base,a.old,a.root,a.source,a.bank,a.out,a.label)
    else:
        v = validate(dict(plan=PLAN,sha256_lf=fingerprints([*FILES,ws.OUT]),
                     cases=[read(a.out/l/'audit.json') for l in ws.PLAN['labels']]))
        write_json(a.out/'audit.json',v)
        if a.publish:
            write_json(OUT,v)
