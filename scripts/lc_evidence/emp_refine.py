"""Independent fixed-policy precision check for the failed empirical rock allocation."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

import numpy as np

from . import emp_paths as ep,sc_rich as rich
from .record import (ROOT,check_hashes,digest,fingerprints,private_directory,read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_refine_20261225.json'
FILES = list(dict.fromkeys([*ep.FILES,*rich.FILES,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
rp = ep.rp


def fit(root,out):
    dst = private_directory(out/'rule')
    src = root/'rules/rock'
    prior = read(src/'metadata.json')
    check_hashes(prior,ep.FILES)
    eng,m,f,sha = ep.fitted_series(root,'rock')
    require(sha==prior['policy'] and prior['plan']==ep.PLAN and
            prior['sample']==digest(src/'training.npz') and
            prior['correction']==digest(src/'rule.npz'),'Training source')
    with np.load(src/'training.npz',allow_pickle=False) as z,np.load(src/'rule.npz',allow_pickle=False) as q:
        np.testing.assert_array_equal(z['tape'],rp.fp.tapes())
        P = q['proj']
        first = [z[k] for k in ('now','after','errors')]
        added = rich.pair.t.spread(z['states'],m.base)
        np.testing.assert_array_equal(P,rp.gp.directions(first[0][:5632],m.real[0]))
    require(len(first[0])==6144 and added.shape==(512,27),'Same expanded support')
    parts = [first]
    for j in range(0,len(added),32):
        parts.append(rp.fp.draw(m,f,added[j:j+32],eng.KEEP)[1:])
        print(j+32,flush=True)
    u,v,r = [np.vstack(a) for a in zip(*parts,strict=True)]
    require(u.shape==(6656,23) and v.shape==(6656,8,23) and r.shape==(6656,26),'Rows')
    obj = eng.Jets()
    np.testing.assert_array_equal(obj.policy.real[0],m.real[0])
    A = rich.basis(u@P)
    B = sum(rich.basis(v[:,i]@P)/8. for i in range(8))
    beta,stats = rp.gp.correction(A,B,r[:,rp.fp.KEEP],obj.b,obj.d)
    require(beta.shape==(646,24) and np.isfinite(beta).all(),'Rich basis')
    with (dst/'rule.npz').open('xb') as h:
        np.savez_compressed(h,proj=P,beta=beta)
    with (dst/'training.npz').open('xb') as h:
        np.savez_compressed(h,added=added,now=u,after=v,errors=r)
    info = dict(s=4,label='rock',sha256_lf=fingerprints(FILES),plan=PLAN,policy=sha,
                original=prior['sample'],initial=prior['correction'],ratio=rp.ft.tables(f),
                sample=digest(dst/'training.npz'),correction=digest(dst/'rule.npz'),metrics=stats)
    write_json(dst/'metadata.json',info)
    print(stats,flush=True)


def frozen(root,out,label):
    if label=='mix':
        return ep.frozen(root,label)
    require(label=='rock','Selected policy')
    scope = dict(rp.load.__globals__,series=lambda b,o,r,s,l:ep.fitted_series(root,l),
                 location=lambda r,s,l:out/'rule',FILES=FILES,PLAN=PLAN,
                 gp=SimpleNamespace(basis=rich.basis))
    m,f,meta = FunctionType(rp.load.__code__,scope)(None,None,out,4,label)
    require(meta['original']==digest(root/'rules/rock/training.npz') and
            meta['initial']==digest(root/'rules/rock/rule.npz'),'Original projection')
    return m,rich.pair.memoize(f),meta


def driver(root):
    d = ep.driver()
    d.location = lambda out,s,l,k:out/'histories'/l/k
    d.jp = SimpleNamespace(PLAN=d.jp.PLAN,load=lambda b,o,r,s,l:frozen(root,r,l))
    d.DESIGNS = {k:PLAN[k] for k in ('replay','fresh')}
    d.FILES = FILES
    d.PLAN = dict(d.PLAN,designs=d.DESIGNS,scope=PLAN,training=PLAN,solver=PLAN)
    np.testing.assert_array_equal(d.tape('replay'),ep.driver().tape('paired'))
    n,h,seed = PLAN['fresh']
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(d.tape('fresh'),np.c_[np.arange(n),rng.integers(16,size=(n,h-1))])
    require(not np.array_equal(d.tape('fresh')[:,:120],d.tape('replay')) and
            d.PLAN['limit']==PLAN['gate']['limit'] and
            d.PLAN['settlement']==PLAN['gate']['settlement'],'Fresh and frozen')
    return d


def unpack(root,out,label,design):
    x = ep.sp.jc.unpack
    d = driver(root)
    paths = SimpleNamespace(PLAN=ep.sp.jc.paths.PLAN,ja=d.ja)
    reader = FunctionType(x.__code__,dict(x.__globals__,paths=paths,ratio=SimpleNamespace(driver=lambda:d)))
    return reader(out,4,label,design,'emp_refine')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--step',choices=['fit','replay','fresh'],required=True)
    p.add_argument('--case',choices=['rock','mix'],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    require(a.case=='rock' or a.step=='fresh','Only included cases')
    if a.step=='fit':
        fit(a.root,a.out)
    else:
        driver(a.root).run(None,None,a.out,4,a.case,a.step,a.resume)
        print(unpack(a.root,a.out,a.case,a.step)[0],flush=True)
