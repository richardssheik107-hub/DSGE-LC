"""Locate inherited-stock stress failures relative to the archived R6 training designs."""
import argparse
from pathlib import Path

import numpy as np

from . import inherited_inventory_read as inh, rule_coverage as rc
from .record import (ROOT,VERIFY,check_hashes,digest,finish,fingerprints,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_stock_support_20261225.json'
OUT = VERIFY/'lc_evidence_stock_support_20261225.json'
FILES = list(dict.fromkeys([*inh.FILES,inh.OUT,*rc.FILES,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
rp = rc.rp


def count(x):
    return int(np.sum(x))


def summarize(h,mask,fail,raw,cols):
    require(len(h)>0 and np.isfinite(h).all(),'Leverage')
    counts = (raw>PLAN['threshold']).sum(0)
    ids = [cols.index('E35.bond_euler_'+name) for name in ('WID[0]','WID[1]','WID[2]','F')]
    any_bond = (raw[:,ids]>PLAN['threshold']).any(1)
    require(np.array_equal(raw.max(1)>PLAN['threshold'],fail),'Distinct numerical failures')
    return dict(n=len(h),above=count(h>1.),leverage=[float(h.min()),float(np.median(h)),float(h.max())],
                marginal_stock=count(mask[:,14]),wealth=count(mask[:,10:13].any(1)),
                other=count(np.delete(mask,[10,11,12,14],1).any(1)),any_raw=count(mask.any(1)),
                bonds=count(any_bond),equations={k:int(v) for k,v in zip(cols,counts,strict=True) if v})


def one(base,old,root,folder,c):
    s,l = c['s'],c['label']
    m,_,meta = rp.load(base,old,root,s,l)
    e = rp.jp.ja.engine(s,l)
    require(tuple(e.KEEP[[10,11,12,14]])==(11,12,13,18),'Coordinates')
    a = rp.location(root,s,l)
    with np.load(a/'training.npz',allow_pickle=False) as b,np.load(a/'rule.npz',allow_pickle=False) as f:
        train = b['now'][rp.jp.PLAN['excluded']*b['tape'].shape[0]:]
        np.testing.assert_array_equal(b['tape'],rp.fp.tapes())
        P = f['proj']
    require(train.shape==(5632,23) and rp.gp.basis(train@P).shape==(5632,442),'Projection')
    y,err,failed = [],[],[]
    cols = None
    for t in inh.pb.dates():
        file = inh.pb.folder(folder,s,l)/f't{t}.npz'
        require(digest(file)==c['audit']['dates'][str(t)]['file'],'Endowments')
        with np.load(file,allow_pickle=False) as z:
            if cols is None:
                cols = z['columns'].tolist()
            require(cols==z['columns'].tolist(),'Equations')
            u = rp.fp.coordinates(m,z['state'].reshape(-1,27),z['spot'].ravel(),e.KEEP)
            y.append(u.reshape(8,256,-1))
            err.append(np.abs(z['raw']).reshape(8,256,-1))
            failed.append(inh.ii.flags(z).reshape(8,256))
    states,raw,fail = [np.concatenate(k,axis=1) for k in [y,err,failed]]
    np.testing.assert_array_equal(fail.sum(1),c['by_arm']['failed'])
    ref,h = rc.leverage(train,states.reshape(-1,23),P)
    h = h.reshape(8,-1)/ref
    mask = (states<train.min(0))|(states>train.max(0))
    stats = []
    for j,amount in enumerate(inh.ii.PLAN['sizes']):
        for bad in (False,True):
            select = (fail==bad)&(np.arange(8)[:,None]//4==j)
            if select.any():
                d = summarize(h[select],mask[select],fail[select],raw[select],cols)
                stats.append(dict(size=amount,failed=bad,**d))
    return dict(s=s,label=l,training=meta['sample'],projection=meta['correction'],ref=ref,stats=stats)


def validate(v):
    check_hashes(v,FILES)
    c = inh.validate(read(inh.OUT))
    grid = inh.br.validate(read(inh.br.OUT))
    require(v['plan']==PLAN and len(v['cases'])==6,'Protocol')
    for a,r,p in zip(v['cases'],c['cases'],grid['groups'],strict=True):
        data = p['audit']['history']
        require(a['training']==data['training'] and a['projection']==data['correction']
                and (a['s'],a['label'])==(r['s'],r['label']) and a['ref']>0.,'Same R6 training')
        for j,h in enumerate(inh.ii.PLAN['sizes']):
            selected = [q for q in a['stats'] if q['size']==h]
            n = sum(r['by_arm']['failed'][4*j:4*j+4])
            require(sum(q['n'] for q in selected)==10240 and
                    sum(q['n'] for q in selected if q['failed'])==n,'Complete group')
        for q in a['stats']:
            require(q['failed']==bool(q['equations']) and
                    all(0<=q[k]<=q['n'] for k in ['above','marginal_stock','wealth','other','any_raw','bonds']),
                    'Numerical diagnostics')
    return v


def run(base,old,root,folder,out):
    private_directory(out)
    data = inh.validate(read(inh.OUT))
    cases = []
    for c in data['cases']:
        a = one(base,old,root,folder,c)
        cases.append(a)
        print(c['s'],c['label'],[(d['n'],d['bonds'],d['above']) for d in a['stats']],flush=True)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))
    return finish(out,v,{})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','folder','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.old,a.root,a.folder,a.out)
    if a.publish:
        write_json(OUT,v)
