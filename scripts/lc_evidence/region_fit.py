"""R7C-R. Offline solution of a weighted, common projection on the expanded region."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import tempfile
import os

import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve
from scipy.linalg.blas import dsyrk

from . import region_nodes as nodes
from .record import (digest, fingerprints, check_hashes, read, private_directory,
                     write_json, require)

s = nodes.prev.ck.fit
w = nodes.w
rational = w.rational
P = len(s.P)
COMMON = s.OLD
FILES = [*nodes.FILES,Path(__file__).resolve()]
VARIANTS = {'R': (4,7), 'B': (3,5,7), 'C':(3,5,7,9)}


def features(z,det,variant):
    y = np.column_stack([z[:,:10],1-det[:,1:]])
    terms = y[:,s.P]*y[:,s.Q]*y[:,s.R]
    u = det.prod(axis=1,keepdims=True)
    block_i = np.hstack([terms / u**k for k in VARIANTS[variant]])
    block_f = terms/u**5
    return block_i,block_f


def size(variant):
    return COMMON+P*(1+len(VARIANTS[variant]))


class Region(w.Candidate):
    def __init__(self,m,coefs,variant):
        require(coefs.shape==(size(variant),),'Wrong policy shape')
        super().__init__(m,w.unroll(coefs[:COMMON]))
        self.variant = variant
        self.extra = coefs[COMMON:].copy()
        self.extra.setflags(write=False)

    def evaluate(self,z,only_price=False):
        if only_price:
            return super().evaluate(z,True)
        y = rational.evaluate_table(z,self.tables[0],7)
        levels = 1+y[:,rational.OWNERS]
        require(np.min(levels)>0,'Nonpositive consumption denominator')
        d = levels.prod(axis=1,keepdims=True)
        for j,power in enumerate(rational.POWERS,1):
            y += rational.evaluate_table(z,self.tables[j],7-2*j)/d**power
        shift = w.basis(z,levels)@self.weights[:128]
        shift[:,[8,10]] += w.enrich(z,levels)@self.weights[128:,[8,10]]
        add_i,add_f = features(z,levels,self.variant)
        shift[:,8] += add_i@self.extra[:-P]
        shift[:,10] += add_f@self.extra[-P:]
        return y+self.offset/d**7+shift


def matrix(lin,variant):
    raw,d,z,det = lin
    i,f = features(z.reshape(-1,14),det.reshape(-1,3),variant)
    def extra(j,b):
        return (d[:,:,:,j]@b.reshape(len(raw),9,-1)).reshape(len(raw)*18,-1)
    return np.column_stack([w.matrix(lin),extra(8,i),extra(10,f)])


def operator(lin,variant,ridge,cache):
    """Blockwise normal equations. Cache the weighted Jacobian outside the repository."""
    n,p = len(lin[0]),size(variant)
    weight = np.ones(18)
    weight[[7,9]] = 2.
    # Controls have highly disparate influence. Retain the parent position penalty.
    gram = np.zeros((p,p),order='F')
    for i in range(0,n,320):
        a = matrix(tuple(v[i:i+320] for v in lin),variant)
        a.reshape(-1,18,p)[:] *= weight[None,:,None]
        gram = dsyrk(1.,a.T,beta=1.,c=gram,overwrite_c=1)
        np.save(cache,a,allow_pickle=False)
    scale = np.sqrt(np.diag(gram))
    require(np.min(scale)>0,'Empty columns')
    scale[:128*18].reshape(-1,18)[:,16:] *= 1e5
    gram /= scale
    gram /= scale[:,None]
    gram.flat[::p+1] += ridge
    factor = cho_factor(gram,overwrite_a=True)

    def update(raw):
        rhs = np.zeros(p)
        cache.seek(0)
        for i in range(0,n,320):
            a = np.load(cache,allow_pickle=False)
            rhs -= a.T@(weight*raw[i:i+320]).ravel()
        return cho_solve(factor,rhs/scale)/scale
    return update


def assess(task):
    base,xx,variant,coef = task
    m = w.original(*nodes.sn.locations(base)[:2])
    return w.reduced(Region(m,coef,variant),xx)


def peaks(a):
    k = np.unravel_index(abs(a).argmax(),a.shape)
    return dict(peak=float(abs(a[k])),at=list(map(int,k)),p999=float(np.quantile(abs(a).max(1),.999)),
                per_condition=abs(a).max(axis=0).tolist(),
                n_over=int((abs(a).max(axis=1)>1e-8).sum()))


def fit(base,root,variant,ridge,steps,workers):
    start = time.monotonic()
    folder = private_directory(root/('拟合_'+variant))
    cache = tempfile.TemporaryFile(mode='w+b',dir=folder)
    hashes = fingerprints(FILES)
    source = root/'开发网格'
    (x,*lin),probe = nodes.load(base,source)
    print('cases',len(x),len(probe),'features',size(variant),flush=True)
    solve = operator(lin,variant,ridge,cache)
    raw = lin[0]
    print('computed Gram',round(time.monotonic()-start,2),flush=True)
    xx = np.vstack([x,probe])
    coef = np.zeros(size(variant))
    record = []
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'
    with cache, ProcessPoolExecutor(max_workers=workers) as pool:
        for j in range(steps):
            delta = solve(raw)
            coef += delta
            jobs = [(base,v,variant,coef) for v in np.array_split(xx,workers*2)]
            actual = np.vstack(list(pool.map(assess,jobs)))
            require(np.all(np.isfinite(actual)) and hashes==fingerprints(FILES),'Changed input')
            raw = actual[:len(x)]
            name = f'step{j+1}.npz'
            with (folder/name).open('xb') as f:
                np.savez(f,coef=coef,errors=actual)
            item = dict(step=j+1,file=name,sha=digest(folder/name),training=peaks(raw),
                        development=peaks(actual[len(x):]),max_change=float(abs(delta).max()))
            record.append(item)
            print('step',j+1,round(time.monotonic()-start,1),item['training']['peak'],
                  item['development']['peak'],item['development']['n_over'],flush=True)
    _,pol,_ = nodes.sn.locations(base)
    info = dict(variant=variant,ridge=ridge,sha256_lf=hashes,inputs=digest(source/'index.json'),
                parent=digest(pol/'policy.json'),evaluation='development only',steps=record,
                numpy=np.__version__,scipy=scipy.__version__,coefficients=len(coef))
    write_json(folder/'fit.json',info)
    return info


def candidate(base,root,variant,step):
    folder = root/('拟合_'+variant)
    desc = read(folder/'fit.json')
    check_hashes(desc,FILES)
    r = desc['steps'][step-1]
    src,pol,_ = nodes.sn.locations(base)
    require(r['step']==step and digest(folder/r['file'])==r['sha'] and
            digest(pol/'policy.json')==desc['parent'],'Weights drift')
    with np.load(folder/r['file'],allow_pickle=False) as f:
        coef = f['coef']
    return Region(w.original(src,pol),coef,variant),coef,desc


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--variant',choices=tuple(VARIANTS),default='R')
    cli.add_argument('--ridge',type=float,default=3e-11)
    cli.add_argument('--steps',type=int,default=4)
    cli.add_argument('--workers',type=int,default=6)
    a=cli.parse_args()
    fit(a.base,a.root,a.variant,a.ridge,a.steps,a.workers)
