"""Independent local replay of #920 addresses, both valuation books and energy terms."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_recipe_joint as j
from .record import require, read

q = j.q


def match(v,k):
    require(v['financial'] and v['numerical'] and len(v['books'])==len(v['checks'])==2,
            'Both sets of collateral checks')
    a = np.array(v['values'])
    require(a.shape==(8,21) and np.isfinite(a).all(),'All eight decision rows')
    for i,(z,r) in enumerate(zip(v['books'],v['checks'],strict=True)):
        require(r['passed'] and not r['bad'] and not r['failed'] and r['limit']<=1.e-8 and
                r['branches']==9360 and r['sign']==2*k+1-i and z['collateral_sign']==1-2*i
                and z['passed'] and z['j']==1 and z['supported']==[True]*8,'All signed witnesses')
        j.marks.same(z['repricing'],a[:,8:10],'Both revaluation legs')
    return a


def split(x,y):
    require(x.ndim==2 and x.shape[1]==len(y)==4 and len(x)>0 and np.isfinite(x).all() and
            np.isfinite(y).all(),'The four primary outcomes')
    dist = np.sqrt(np.square(x-y).sum(1)).mean()
    half = np.sqrt(np.square(x[:,None]-x).sum(2)).mean()/2
    return np.array([dist,half,dist-half])


def check(lab):
    r = read(j.PUBLIC)
    j.verify(r)
    require(q.review(lab)==read(q.PUBLIC),'Signed full policies')
    raw = []
    for d in j.DATES:
        rows = [read(q.folder(lab)/d/f'pair{k}'/'verify.json') for k in range(8)]
        raw.append([np.vstack([match(v['original'] if base else v,k) for k,v in enumerate(rows)])
                    for base in (True,False)])
    for ed in 'AB':
        _,y,_ = j.marks.archive(lab,ed)
        for mark in j.MARKS:
            parts = []
            for d,vals in zip(j.DATES,raw,strict=True):
                s = np.array([split(x[:,:4],y[d][mark][0][:4]) for x in vals])
                j.marks.same(s[:,2],[r['cases'][d][mark][a]['energy'] for a in ('quote','ces')],
                             'Energy from full distance matrix')
                parts.append(s)
            print(ed,mark,np.mean(parts,axis=0).tolist())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda x:Path(x).resolve(),required=True)
    check(parser.parse_args().lab)
