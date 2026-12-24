"""Joint opening-stock and financial-state coverage in the synthetic projection."""
import argparse
from pathlib import Path

import numpy as np

from . import augmented_stock as aug
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,
                     write_json)

DOC = ROOT/'references/lc_evidence_wealth_stock_20261225.json'
OUT = VERIFY/'lc_evidence_wealth_stock_20261225.json'
FILES = [*aug.FILES,aug.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
rp = aug.rp


def spread(x,anchor):
    y = x.copy()
    a,b = PLAN['scale']
    y[:,11:14] = anchor[11:14]+np.sqrt(a/b)*(x[:,11:14]-anchor[11:14])
    return y


def train(base,old,root,prior,out,l):
    d = out/l
    private_directory(d)
    c = next(c for c in aug.validate(read(aug.OUT))['cases'] if c['label']==l)
    e,m,f,sha = rp.series(base,old,root,4,l)
    a = rp.location(root,4,l)
    former = prior/l/'candidate.npz'
    require(digest(former)==c['candidate'] and digest(a/'training.npz')==c['sample']
            and sha==c['policy'] and rp.ft.tables(f)==c['ratio'],'Original rows')
    with np.load(a/'training.npz',allow_pickle=False) as z,np.load(former,allow_pickle=False) as oldfit:
        P = oldfit['proj']
        names = ['now','after','errors']
        parts = [[z[k][512:] for k in names],[oldfit[k] for k in names]]
        x = aug.moves(m,spread(z['states'][-64:],m.base))[1:].reshape(-1,27)
    for j in range(0,len(x),32):
        parts.append(rp.fp.draw(m,f,x[j:j+32],e.KEEP)[1:])
        print(l,j+32,flush=True)
    u,v,r = [np.concatenate(k) for k in zip(*parts,strict=True)]
    require(u.shape==(6144,23) and v.shape==(6144,8,23),'Rows')
    with rp.jp.ja.sr.design(4):
        obj = e.Jets()
    np.testing.assert_array_equal(m.real[0],obj.policy.real[0])
    A = rp.gp.basis(u@P)
    B = sum(rp.gp.basis(v[:,i]@P)/8. for i in range(8))
    beta,stats = rp.gp.correction(A,B,r[:,rp.fp.KEEP],obj.b,obj.d)
    require(np.isfinite(beta).all() and beta.shape==(442,24),'Coefficients')
    with (d/'rule.npz').open('xb') as b:
        np.savez_compressed(b,proj=P,beta=beta,added=x,now=u[-256:],after=v[-256:],errors=r[-256:])
    write_json(d/'fit.json',dict(sha256_lf=fingerprints(FILES),label=l,policy=sha,ratio=c['ratio'],
               prior=c['candidate'],metrics=stats,file=digest(d/'rule.npz')))


def replay(base,old,root,prior,out,l):
    d = out/l
    rec = read(d/'fit.json')
    check_hashes(rec,FILES)
    c = next(c for c in aug.validate(read(aug.OUT))['cases'] if c['label']==l)
    _,m,f,sha = rp.series(base,old,root,4,l)
    require(rec['file']==digest(d/'rule.npz') and rec['prior']==c['candidate'] and
            rec['policy']==sha and rec['ratio']==rp.ft.tables(f) and rec['label']==l,'Frozen')
    with np.load(d/'rule.npz',allow_pickle=False) as z:
        P,beta = z['proj'],z['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Candidate(type(f)):
        def __init__(self):
            self.__dict__.update(vars(f))

        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            a = rp.gp.basis(z[:,:-1]@P)
            if only_price:
                v += a@beta[:,4:5]
            else:
                v[:,:m.npositive] += a@beta
            return v

    rule = Candidate()
    src = prior/l/'transfer.npz'
    require(digest(src)==c['transfer']['file'],'Common grid')
    with np.load(src,allow_pickle=False) as bank:
        original = bank['state']
    panel = aug.st.ir.rj
    ref = panel.validate(read(panel.OUT))['cases'][panel.CASES.index(('ratio',4,l,'long'))]
    hist,z,flags = panel.jc.unpack(root,4,l,'long','ratio')
    require(hist['archive']==ref['archive'] and len(flags)==0,'Reference paths')
    extra = aug.moves(m,z['state'][:,PLAN['dates']])
    for k,x in [('transfer',original),('extra',extra)]:
        rec[k] = aug.assess(m,rule,x,d,k)
    require(digest(d/'rule.npz')==rec['file'],'Single frozen policy')
    write_json(d/'audit.json',rec)


def validate(v):
    check_hashes(v,FILES)
    original = aug.validate(read(aug.OUT))
    require(v['plan']==PLAN and PLAN['arms']==aug.PLAN['arms'] and PLAN['limits']==aug.ii.TOL,'Plan')
    for a,c in zip(v['cases'],original['cases'],strict=True):
        check_hashes(a,FILES)
        require(a['prior']==c['candidate'] and a['label']==c['label'] and a['policy']==c['policy']
                and a['ratio']==c['ratio'] and a['metrics']['width']==442,'Origin')
        for k,n in [('transfer',160),('extra',64)]:
            r = a[k]
            require(r['count']==n and len(r['failed'])==len(r['peak'])==5
                    and all(0<=s<=n for s in r['failed']),'Complete evaluation')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','prior','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--label',choices=PLAN['labels'])
    p.add_argument('--train',action='store_true')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.train:
        train(a.base,a.old,a.root,a.prior,a.out,a.label)
    elif a.label:
        replay(a.base,a.old,a.root,a.prior,a.out,a.label)
    else:
        v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                     cases=[read(a.out/l/'audit.json') for l in PLAN['labels']]))
        write_json(a.out/'audit.json',v)
        if a.publish:
            write_json(OUT,v)
