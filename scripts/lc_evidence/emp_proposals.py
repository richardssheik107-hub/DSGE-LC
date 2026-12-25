"""Long-horizon proposals are sites only. The policy and audit use the original nonlinear law."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import emp_costscale as cost,emp_paths as ep,sc_paired
from .record import (ROOT,digest,fingerprints,private_directory,read,require,
                     check_hashes,write_json)

DOC = ROOT/'references/lc_evidence_emp_proposals_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*ep.FILES,*cost.FILES,*sc_paired.FILES,DOC,Path(__file__).resolve()]))
rp = ep.rp
LABEL = 'rock'
TESTS = PLAN['tests']


def proposed(base):
    model = cost.Stress(0,LABEL,.01)
    sol,info = model.select()
    np.testing.assert_allclose(cost.s.center(model,sol['holdings']),base,atol=2.e-11,rtol=0.)
    n = PLAN['draws']
    rng = np.random.default_rng(PLAN['proposal_seed'])
    signs = rng.integers(16,size=(max(PLAN['horizons']),n))
    x = np.zeros((n,model.ns))
    draws = []
    for month,shock in enumerate(signs,1):
        x = x@sol['transition'].T+model.signs[shock]@model.shock.T
        if month in PLAN['horizons']:
            draws.append(base+model.scale*x)
    a = np.vstack(draws)
    require(a.shape==(2048,27) and np.isfinite(a).all(),'Proposals')
    return a,signs,info


def columns():
    keep = []
    for low,high,n in PLAN['degrees']:
        for d in range(low,high+1):
            for w in combinations_with_replacement([16,17],d):
                for b in combinations_with_replacement(range(4),n):
                    keep.append(w+b)
    require(len(keep)==len(set(keep)),'Unique powers')
    return keep


COLS = columns()


def directions(x,existing):
    v = x[:5632,10:13]
    _,s,vt = np.linalg.svd(v,full_matrices=False)
    w = np.zeros((23,2))
    w[10:13,:] = vt[:2].T*(np.sqrt(len(v))/s[:2])
    np.testing.assert_allclose((x[:5632]@w).T@(x[:5632]@w)/5632,np.eye(2),atol=1.e-10)
    return np.column_stack((existing,w))


def basis(z):
    g = rp.gp.basis(z[:,:16])
    more = np.ones((len(z),len(COLS)),dtype=z.dtype)
    for i in range(7):
        j = [k for k,r in enumerate(COLS) if i<len(r)]
        more[:,j] *= z[:,[COLS[k][i] for k in j]]
    return np.column_stack((g,more))


def fit(root,out):
    dst = private_directory(out/'rule')
    old = root/'rules'/LABEL
    ancestor = read(old/'metadata.json')
    check_hashes(ancestor,ep.FILES)
    eng,m,f,sha = ep.fitted_series(root,LABEL)
    require(sha==ancestor['policy'] and ancestor['plan']==ep.PLAN and
            ancestor['sample']==digest(old/'training.npz') and
            ancestor['correction']==digest(old/'rule.npz'),'Original series')
    with np.load(old/'training.npz',allow_pickle=False) as a,np.load(old/'rule.npz',allow_pickle=False) as b:
        np.testing.assert_array_equal(a['tape'],rp.fp.tapes())
        data = [[a[k] for k in ('now','after','errors')]]
        proj = directions(data[0][0],b['proj'])
    raw,signs,setup = proposed(m.base)
    for j in range(0,len(raw),32):
        data.append(rp.fp.draw(m,f,raw[j:j+32],eng.KEEP)[1:])
        if (j+32)%128==0:
            print(j+32,flush=True)
    u,v,r = [np.vstack(t) for t in zip(*data,strict=True)]
    require((u.shape,v.shape,r.shape)==((8192,23),(8192,8,23),(8192,26)),'Training states')
    with (dst/'training.npz').open('xb') as h:
        np.savez_compressed(h,sites=raw,signs=signs,now=u,after=v,errors=r)
    obj = eng.Jets()
    np.testing.assert_array_equal(m.real[0],obj.policy.real[0])
    X = basis(u@proj)
    Y = np.zeros_like(X)
    for t in range(8):
        Y += basis(v[:,t]@proj)/8.
    beta,stats = rp.gp.correction(X,Y,r[:,rp.fp.KEEP],obj.b,obj.d)
    require(beta.shape==(442+len(COLS),24) and np.isfinite(beta).all(),'Projection')
    with (dst/'rule.npz').open('xb') as h:
        np.savez_compressed(h,proj=proj,beta=beta)
    info = dict(s=4,label=LABEL,sha256_lf=fingerprints(FILES),plan=PLAN,policy=sha,
                parent=ancestor['sample'],prior=ancestor['correction'],ratio=rp.ft.tables(f),
                sample=digest(dst/'training.npz'),correction=digest(dst/'rule.npz'),metrics=stats,
                local=setup)
    write_json(dst/'metadata.json',info)
    print(stats,flush=True)


def frozen(root,out):
    scope = dict(rp.load.__globals__,series=lambda b,o,r,s,l:ep.fitted_series(root,l),
                 location=lambda r,s,l:out/'rule',FILES=FILES,PLAN=PLAN,gp=SimpleNamespace(basis=basis))
    m,f,meta = FunctionType(rp.load.__code__,scope)(None,None,out,4,LABEL)
    require(meta['parent']==digest(root/'rules/rock/training.npz') and
            meta['prior']==digest(root/'rules/rock/rule.npz'),'Source records')
    return m,sc_paired.memoize(f),meta


def driver(root):
    d = ep.driver()
    d.location = lambda out,s,l,k:out/'histories'/l/k
    d.jp = SimpleNamespace(PLAN=d.jp.PLAN,load=lambda b,o,r,s,l:frozen(root,r))
    d.DESIGNS = TESTS
    d.FILES = FILES
    d.PLAN = dict(d.PLAN,designs=TESTS,scope=PLAN,training=PLAN,solver=PLAN)
    for k,(n,h,seed) in TESTS.items():
        rng = np.random.default_rng(seed)
        np.testing.assert_array_equal(d.tape(k),np.c_[np.arange(n),rng.integers(16,size=(n,h-1))])
    require(len(set([PLAN['proposal_seed']]+[v[2] for v in TESTS.values()]))==4 and
            d.PLAN['limit']==PLAN['tolerance']['raw'] and
            d.PLAN['settlement']==PLAN['tolerance']['cash'],'Different seeds, same tolerance')
    return d


def unpack(root,out,design):
    x = ep.sp.jc.unpack
    d = driver(root)
    paths = SimpleNamespace(PLAN=ep.sp.jc.paths.PLAN,ja=d.ja)
    reader = FunctionType(x.__code__,dict(x.__globals__,paths=paths,ratio=SimpleNamespace(driver=lambda:d)))
    return reader(out,4,LABEL,design,'emp_proposals')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--step',choices=['fit',*TESTS],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.step=='fit':
        fit(a.root,a.out)
    else:
        driver(a.root).run(None,None,a.out,4,LABEL,a.step,a.resume)
        print(unpack(a.root,a.out,a.step)[0],flush=True)
