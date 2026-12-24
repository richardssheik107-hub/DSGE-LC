"""Re-evaluate alternative, already frozen representations at inherited-stock failures."""
import argparse
from pathlib import Path

import numpy as np

from . import stock_support as ss
from .record import (ROOT,VERIFY,require,private_directory,check_hashes,fingerprints,digest,
                     read,write_json)

inh,rp = ss.inh,ss.rp
DOC = ROOT/'references/lc_evidence_failure_rules_20261225.json'
OUT = VERIFY/'lc_evidence_failure_rules_20261225.json'
FILES = [*ss.FILES,ss.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)


def select(folder,c):
    parts = []
    for t in inh.pb.dates():
        file = inh.pb.folder(folder,c['s'],c['label'])/f't{t}.npz'
        require(digest(file)==c['audit']['dates'][str(t)]['file'],'Source')
        with np.load(file,allow_pickle=False) as z:
            bad = inh.ii.flags(z)
            ix = np.argwhere(bad)
            parts.append((np.column_stack([np.full(len(ix),t),ix]),z['state'][bad],z['peak'][bad]))
    key,x,peak = [np.concatenate(a) for a in zip(*parts,strict=True)]
    require(len(key)==sum(c['by_arm']['failed'])==len(np.unique(key,axis=0)),'Failure universe')
    return key,x,peak


def evaluate(m,f,x):
    reports = []
    for a in range(0,len(x),16):
        _,_,rows = inh.pb.ja.evaluate(m,f,x[a:a+16])
        reports.extend(rows)
    cols = list(reports[0]['raw'])
    require(all(list(r['raw'])==cols for r in reports),'Equations')
    raw = np.array([list(r['raw'].values()) for r in reports])
    d = {k:np.array([r[k] for r in reports]) for k in ['peak','floor','settlement']}
    np.testing.assert_array_equal(d['peak'],np.abs(raw).max(1))
    return cols,dict(raw=raw,**d)


def summarize(z,cols):
    fail = inh.ii.flags(z)
    n = len(z['peak'][0])
    require(fail.shape==(3,n) and fail[0].all() and n and
            all(np.isfinite(z[k]).all() for k in ['raw','peak','settlement','floor']),'Replay')
    counts = (abs(z['raw'])>inh.ii.TOL['residual']).sum(1)
    data = []
    for i in range(3):
        ratio = z['peak'][i]/z['peak'][0]
        data.append(dict(bad=int(fail[i].sum()),peak=float(z['peak'][i].max()),
                         floor=float(z['floor'][i].min()),cash=float(z['settlement'][i].max()),
                         ratios=[float(ratio.min()),float(np.median(ratio)),float(ratio.max())],
                         equations={k:int(w) for k,w in zip(cols,counts[i],strict=True) if w}))
    return dict(n=n,rules=data,both=int((fail[1]&fail[2]).sum()))


def run(base,old,root,folder,out,label):
    cases = inh.validate(read(inh.OUT))['cases']
    c = next(c for c in cases if (c['s'],c['label'])==(4,label))
    key,x,peak = select(folder,c)
    dest = out/label
    private_directory(dest)
    args = base,old,root,4,label
    m,f,meta = rp.load(*args)
    e,b,g,sha = rp.series(*args)
    a,h,info = rp.jp.load(*args)
    require(meta['policy']==sha and meta['ratio']==rp.ft.tables(g),'Shared origin')
    blocks = []
    for model,rule in ((m,f),(b,g),(a,h)):
        for attr in ('eps','prob','base','k','kI'):
            np.testing.assert_array_equal(getattr(model,attr),getattr(m,attr))
        require(getattr(model,'link',0)==getattr(m,'link',0),'Cost')
        cols,z = evaluate(model,rule,x)
        if blocks:
            require(names==cols,'Same conditions')
        names = cols
        blocks.append(z)
        print(label,len(x),inh.ii.flags(z).sum(),z['peak'].max(),flush=True)
    data = {k:np.stack([z[k] for z in blocks]) for k in blocks[0]}
    np.testing.assert_allclose(data['peak'][0],peak,atol=2.e-13,rtol=0.)
    file = dest/'replay.npz'
    with file.open('xb') as stream:
        np.savez_compressed(stream,key=key,state=x,columns=names,**data)
    write_json(dest/'audit.json',dict(label=label,sha256_lf=fingerprints(FILES),file=digest(file),
               policy=sha,ratio=meta['ratio'],r6=meta['correction'],g6=info['correction'],
               **summarize(data,names)))


def validate(v):
    check_hashes(v,FILES)
    groups = ss.validate(read(ss.OUT))['cases']
    require(v['plan']==PLAN,'Design')
    refs = [c for c in groups if any(z['failed'] for z in c['stats'])]
    for c,r in zip(v['cases'],refs,strict=True):
        check_hashes(c,FILES)
        n = sum(z['n'] for z in r['stats'] if z['failed'])
        require((r['s'],r['label'])==(4,c['label']) and c['r6']==r['projection'] and
                n==c['n']==c['rules'][0]['bad'] and len(c['rules'])==3,'Population')
        a,b,d = [z['bad'] for z in c['rules']]
        require(max(0,b+d-a)<=c['both']<=min(b,d)<=max(b,d)<=a,'Overlap')
    return v


def combine(out):
    cases = []
    for label in ['separate','plus','minus']:
        d = out/label
        c = read(d/'audit.json')
        require(c['file']==digest(d/'replay.npz'),'File')
        with np.load(d/'replay.npz',allow_pickle=False) as z:
            for k,v in summarize(z,z['columns'].tolist()).items():
                require(c[k]==v,'Recount')
        cases.append(c)
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','folder','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--label',choices=['separate','plus','minus'])
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.label:
        run(a.base,a.old,a.root,a.folder,a.out,a.label)
    else:
        v = combine(a.out)
        write_json(a.out/'audit.json',v)
        if a.publish:
            write_json(OUT,v)
