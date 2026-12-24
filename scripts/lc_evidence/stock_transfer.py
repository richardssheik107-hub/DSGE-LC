"""Test whether the same representations travel to other opening-stock changes."""
import argparse
from pathlib import Path

import numpy as np

from . import failure_rules as fr, inventory_reset as ir
from .record import (ROOT,VERIFY,require,private_directory,check_hashes,fingerprints,digest,
                     read,write_json)

DOC = ROOT/'references/lc_evidence_stock_transfer_20261225.json'
OUT = VERIFY/'lc_evidence_stock_transfer_20261225.json'
FILES = list(dict.fromkeys([*fr.FILES,*ir.FILES,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)


def summarize(z):
    bad = ir.ii.flags(z)
    require(bad.shape==(2,5,32,5) and all(np.isfinite(z[k]).all()
            for k in ['peak','floor','settlement','raw']),'Complete panel')
    np.testing.assert_array_equal(np.abs(z['raw']).max(-1),z['peak'])
    return dict(bad=bad.sum((2,3)).tolist(),peak=z['peak'].max((2,3)).tolist(),
                both=(bad[0]&bad[1]).sum((1,2)).tolist(),
                floor=float(z['floor'].min()),cash=float(z['settlement'].max()))


def run(base,old,root,out,label):
    v = ir.rj.validate(read(ir.rj.OUT))
    ref = v['cases'][ir.rj.CASES.index(('ratio',4,label,'long'))]
    rec,z,_ = ir.jc.unpack(root,4,label,'long','ratio')
    dest = out/label
    private_directory(dest)
    args = base,old,root,4,label
    m,f,meta = fr.rp.load(*args)
    _,b,g,sha = fr.rp.series(*args)
    require(meta['policy']==sha==ref['policy'] and meta['ratio']==fr.rp.ft.tables(g)==ref['ratio']
            and ref['correction']==meta['correction'] and rec['archive']==ref['archive']
            and PLAN['limits']==ir.ii.TOL and np.array_equal(m.prob,np.full(16,1./16)),
            'Frozen policies')
    t = np.array(PLAN['times'])
    u = z['state'][:,t]
    np.testing.assert_allclose(u[...,18],z['inv'][:,t-1],atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(u[...,17],z['planned'][:,t-1],atol=1.e-13,rtol=0.)
    p,q = float(m.c0.spot),float(m.c0.q)
    x = np.stack([ir.ii.move(u,q,p,*a) for a in PLAN['arms']])
    rows = []
    for model,rule in [(m,f),(b,g)]:
        for attr in ('eps','prob','base','k','kI'):
            np.testing.assert_array_equal(getattr(model,attr),getattr(m,attr))
        require(getattr(model,'link',0.)==getattr(m,'link',0.),'Cost')
        for j,y in enumerate(x):
            names,d = fr.evaluate(model,rule,y.reshape(-1,27))
            if rows:
                require(cols==names,'Same equations')
            cols = names
            rows.append(d)
            print(label,len(rows),j,ir.ii.flags(d).sum(),d['peak'].max(),flush=True)
    data = {k:np.stack([d[k] for d in rows]).reshape(2,5,32,5,*rows[0][k].shape[1:]) for k in rows[0]}
    np.testing.assert_array_equal(ir.ii.flags(data)[0,0],~z['passed'][:,t])
    file = dest/'transfer.npz'
    with file.open('xb') as stream:
        np.savez_compressed(stream,columns=cols,state=x,**data)
    write_json(dest/'audit.json',dict(label=label,sha256_lf=fingerprints(FILES),file=digest(file),
               p=p,q=q,archive=ref['archive'],policy=sha,ratio=meta['ratio'],correction=meta['correction'],
               **summarize(data)))


def validate(v):
    check_hashes(v,FILES)
    refs = ir.rj.validate(read(ir.rj.OUT))
    require(v['plan']==PLAN and PLAN['limits']==ir.ii.TOL,'Design')
    for c,l in zip(v['cases'],PLAN['labels'],strict=True):
        check_hashes(c,FILES)
        ref = refs['cases'][ir.rj.CASES.index(('ratio',4,l,'long'))]
        require(c['label']==l and all(c[k]==ref[k] for k in ['archive','policy','ratio','correction'])
                and c['bad'][0][0]==0,'Provenance')
        require(len(c['bad'])==len(c['peak'])==2 and len(c['both'])==5,'Policies')
        for a,b,n in zip(*c['bad'],c['both'],strict=True):
            require(max(0,a+b-160)<=n<=min(a,b)<=max(a,b)<=160,'Counts')
    return v


def combine(out):
    cases = []
    for l in PLAN['labels']:
        d = out/l
        c = read(d/'audit.json')
        require(c['file']==digest(d/'transfer.npz'),'File')
        with np.load(d/'transfer.npz',allow_pickle=False) as z:
            for k,v in summarize(z).items():
                require(c[k]==v,'Recount')
        cases.append(c)
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--label',choices=PLAN['labels'])
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.label:
        run(a.base,a.old,a.root,a.out,a.label)
    else:
        v = combine(a.out)
        write_json(a.out/'audit.json',v)
        if a.publish:
            write_json(OUT,v)
