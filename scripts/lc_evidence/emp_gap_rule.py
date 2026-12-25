"""Read back frozen price risks, independent of the empirical price comparison."""
import argparse
from pathlib import Path
import numpy as np

from . import emp_paired as paired
from .record import ROOT,check_hashes,digest,fingerprints,private_directory,read,require,write_json

DOC = ROOT/'references/lc_evidence_emp_gap_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*paired.FILES,DOC,Path(__file__).resolve()]))
CASES = paired.ep.CASES
EPS = PLAN['tests']['same_policy']


def audit(root,label,out):
    directory = private_directory(out/label)
    r,z,fail = paired.check_path(root,label)
    m,f,info = paired.ep.frozen(root,label)
    require(info['policy']==r['policy'] and info['correction']==r['correction'] and
            np.array_equal(m.prob,np.ones(16)/16) and np.all(abs(m.eps)==1.) and
            len(np.unique(m.eps,axis=0))==16,'Full base kernel')
    raw = np.empty((16,120,16))
    current = ['spot','forward','q','inv','physical','next_bonds','h']
    err = {}
    def check(key,v,w):
        distance = float(np.max(abs(v-w)))
        err[key] = max(err.get(key,0.),distance)
        require(err[key]<EPS,key)
    for t in range(120):
        X = z['state'][:,t,:]
        a = f(X)
        for k in current:
            if k=='next_bonds':
                check('bonds',a[k].sum(1),0.)
            elif k=='h':
                check('positions',a[k].sum(1),0.)
            else:
                check(k,a[k],z[k][:,t])
        Y = m.successors(X,a)
        children = [f(y) for y in np.split(Y.reshape(-1,m.ns),8)]
        future = np.concatenate([p['spot'] for p in children]).reshape(16,16)
        for h in children:
            check('future_positions',h['h'].sum(1),0.)
            check('future_bonds',h['next_bonds'].sum(1),0.)
        check('forecast',future@m.prob,z['forecast'][:,t])
        check('premium',future@m.prob-a['forward'],z['premium'][:,t])
        require(future.min()>0. and np.isfinite(future).all(),'Successor spot')
        raw[:,t] = future
        if t<119:
            idx = (np.arange(16),z['sign'][:,t+1].astype(int))
            check('continuity',Y[idx],z['state'][:,t+1,:])
            check('realized',future[idx],z['spot'][:,t+1])
        if (t+1)%12==0:
            print(label,t+1,max(err.values()),flush=True)
    file = directory/'prices.npz'
    with file.open('xb') as h:
        np.savez_compressed(h,prices=raw,forward=z['forward'],now=z['spot'],forecast=z['forecast'],
                            signs=z['sign'],passed=z['passed'])
    rec = dict(sha256_lf=fingerprints(FILES),design=PLAN,case=label,archive=r['archive'],
               policy=r['policy'],correction=r['correction'],failures=r['failures'],
               checks=err,artifact=digest(file))
    write_json(directory/'audit.json',rec)
    return rec


def load(out,label):
    file = out/label/'prices.npz'
    rec = read(file.parent/'audit.json')
    check_hashes(rec,FILES)
    require(rec['case']==label and rec['design']==PLAN and rec['artifact']==digest(file)
            and max(rec['checks'].values())<EPS,'Provenance')
    with np.load(file,allow_pickle=False) as z:
        b = dict(z)
    require(b['prices'].shape==(16,120,16) and b['prices'].min()>0 and
            1920-b['passed'].astype(bool).sum()==rec['failures'],'Coverage')
    np.testing.assert_allclose(b['prices'].mean(2),b['forecast'],rtol=0,atol=EPS)
    picked = np.take_along_axis(b['prices'][:,:-1],b['signs'][:,1:,None].astype(int),axis=2)
    np.testing.assert_allclose(picked[:,:,0],b['now'][:,1:],atol=EPS,rtol=0.)
    return rec,b


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--label',choices=CASES,required=True)
    args = p.parse_args()
    rec = audit(**vars(args))
    require(rec==load(args.out,args.label)[0],'Exact read-back')
