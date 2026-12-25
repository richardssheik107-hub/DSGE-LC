"""Replay the 325 mix policy and check every first successor with the same kernel."""
import argparse
from pathlib import Path
import numpy as np

from . import emp_cross_read as cross, sc_paired, joint_audit as driver_audit
from .record import ROOT, digest, fingerprints, read, require, write_json

DOC = ROOT/'references/lc_evidence_live_branches_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*cross.FILES,cross.OUT,*sc_paired.FILES,DOC,Path(__file__).resolve()]))
ep = cross.cross.ep
TOL = PLAN['gate']
KEYS = ['spot','forward','q','inv','physical','earmarked','client','q_sc','q_mica','q_salt',
        'c','planned','consumption','h','next_bonds','bond_price','hurry','adjust_deriv',
        'arrivals_sc','reserve_sc','use_sc']


def history(run,design):
    record = cross.validate(read(cross.OUT))
    root = run/'重解A'
    if design=='paired':
        r,z,bad = cross.audit.original.check_path(root,'mix')
        stored = next(v for v in read(cross.audit.pair.OUT)['paths'] if v['label']=='mix')
    else:
        r,z,bad = cross.collect(root,run/'扩阶A',run/'长程布点A',run/'配对补全A','mix',design)
        stored = next(v for v in record['rows'] if v['draw']==design and v['variant']=='mix')
    require(all(stored[k]==v for k,v in r.items()) and not bad,'Original certified parent')
    n,h,seed = PLAN['versions'][design]
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(z['sign'],np.c_[np.arange(n),rng.integers(16,size=(n,h-1))])
    require(n==16 and h%12==0 and z['state'].shape==(n,h,27),'Source dimensions')
    return r,z


def raw(rows,labels):
    require(len(rows)==16 and all(list(r['raw'])==labels for r in rows)
            and len(labels)==560,'Original condition inventory')
    x = np.array([list(r['raw'].values()) for r in rows])
    vec = {k:np.array([r[k] for r in rows]) for k in ('floor','peak','settlement')}
    np.testing.assert_array_equal(abs(x).max(axis=1),vec['peak'])
    ok = (vec['peak']<=TOL['raw'])&(vec['floor']>0.)&(vec['settlement']<=TOL['settlement'])
    require(np.isfinite(x).all() and all(np.isfinite(v).all() for v in vec.values()),'Finite gates')
    return dict(raw=x,passed=ok,**vec)


def month(m,f,src,t):
    x = src['state'][:,t]
    parent,y,rec = driver_audit.evaluate(m,f,x)
    labels = list(rec[0]['raw'])
    orig = raw(rec,labels)
    dist = {}
    for k in KEYS:
        if k not in src:
            continue
        dist[k] = float(np.max(abs(parent[k]-src[k][:,t])))
    for k in ('floor','peak','settlement'):
        dist[k] = float(np.max(abs(orig[k]-src[k][:,t])))
    np.testing.assert_array_equal(orig['passed'],src['passed'][:,t])
    nxt = []
    for i in range(16):
        child,leaves,r = driver_audit.evaluate(m,f,y[i])
        require(leaves.shape==(16,16,27) and np.isfinite(leaves).all(),'Second transitions')
        nxt.append(dict(**{k:child[k] for k in KEYS},**raw(r,labels)))
    zz = {k:np.stack([u[k] for u in nxt]) for k in nxt[0]}
    require(all(np.isfinite(v).all() for v in zz.values()),'Finite branch outcomes')
    dist['mean'] = float(np.max(abs(zz['spot'].mean(1)-src['forecast'][:,t])))
    if t+1<src['spot'].shape[1]:
        j = np.arange(16),src['sign'][:,t+1].astype(int)
        dist['transition'] = float(np.max(abs(y[j]-src['state'][:,t+1])))
        for k in ('spot','q','forward','inv','consumption','peak','floor'):
            dist['realized_'+k] = float(np.max(abs(zz[k][j]-src[k][:,t+1])))
        np.testing.assert_array_equal(zz['passed'][j],src['passed'][:,t+1])
    require(max(dist.values())<=TOL['match'],'Matching replay '+str(dist))
    return dict(**zz,state=y,parent_raw=orig['raw']),labels,max(dist.values())


def provenance(record,design):
    return dict(sha256_lf=fingerprints(FILES),plan=PLAN,case=design,
                archive=record['archive'],policy=record['policy'],projection=record['correction'])


def verified(folder,start,meta):
    file = folder/f't{start}.npz'
    row = read(file.with_suffix('.json'))
    require(row['input']==meta and row['start']==start and row['sha256']==digest(file),'Block')
    return row


def run_case(run,dest,design,begin=0,stop=None,resume=False):
    folder = (dest/design).resolve()
    require(not folder.is_relative_to(ROOT),'Private folder only')
    folder.mkdir(exist_ok=True,parents=True)
    r,src = history(run,design)
    height = src['spot'].shape[1]
    if stop is None:
        stop = height
    require(0<=begin<stop<=height and not (begin%12 or stop%12),'Block alignment')
    meta = provenance(r,design)
    m,f,info = ep.frozen(run/'重解A','mix')
    require(info['policy']==r['policy'] and info['correction']==r['correction']
            and np.array_equal(m.prob,np.ones(16)/16) and np.all(abs(m.eps)==1)
            and len(np.unique(m.eps,axis=0))==16,'Original rule and probability')
    f = sc_paired.memoize(f)
    print(design,begin,stop,'loaded',flush=True)
    for start in range(begin,stop,12):
        file = folder/f't{start}.npz'
        if resume and file.with_suffix('.json').exists():
            verified(folder,start,meta)
            continue
        require(not file.exists() and not file.with_suffix('.json').exists(),'Existing block')
        stack = []
        mismatch = 0.
        for t in range(start,start+12):
            item,labs,err = month(m,f,src,t)
            if stack:
                require(labels==labs,'Stable equation layout')
            labels = labs
            stack.append(item)
            mismatch = max(mismatch,err)
            if t==begin:
                print('first',design,t,item['peak'].max(),err,flush=True)
        data = {k:np.stack([u[k] for u in stack]) for k in stack[0]}
        with file.open('xb') as h:
            np.savez_compressed(h,**data,labels=labels,gamma=m.p.gamma)
        row = dict(input=meta,start=start,sha256=digest(file),replay=mismatch,
                   peak=float(data['peak'].max()),floor=float(data['floor'].min()),
                   settlement=float(data['settlement'].max()),bad=int((~data['passed']).sum()))
        write_json(file.with_suffix('.json'),row)
        verified(folder,start,meta)
        print(design,start+12,row['peak'],row['bad'],mismatch,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--design',choices=PLAN['versions'],required=True)
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--stop',type=int)
    p.add_argument('--resume',action='store_true')
    run_case(**vars(p.parse_args()))
