"""Fixed-basis offline correction for R26. No online roots, validation data or path labels."""
import argparse
import gc
from itertools import combinations_with_replacement
from pathlib import Path
from time import monotonic
import tempfile

import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve
from scipy.linalg.blas import dsyrk

from . import firm_jacobian as jac
from .record import (read,check_hashes,digest,fingerprints,private_directory,require,write_json)

nodes = jac.nodes
rat = nodes.rat
FILES = [*jac.FILES,Path(__file__).resolve()]
PLAN = dict(steps=4,ridge=2e-12,owner_weight=2.,portfolio_penalty=1e5,
            common=[7,5,3,2],quadratic=[5,3],producer=[3,5,7],finance=[5],
            note='Precommitted final iterate. All blocks in one weighted system. '
                 'Numerical correction of normalized actions only. No change in primitives.')
P,Q = np.triu_indices(15)
A,B,C = np.array(list(combinations_with_replacement(range(15),3))).T
# Fifteen coordinates independent of direct producer wealth.
# Thirteen non-financial states, then the two other consumption ratios.
PAIRS = np.array([j for j,(a,b) in enumerate(zip(P,Q,strict=True))
                  if (a<3 and b in (0,1,2,5,13,14)) or a>=13])
REST = np.setdiff1d(np.arange(len(P)),PAIRS)
CORE = (16+len(PAIRS))*len(PLAN['common'])
BASIS = (CORE*21,len(REST)*len(PLAN['quadratic'])*2,
         len(A)*len(PLAN['producer']),len(A)*len(PLAN['finance']))
SIZE = sum(BASIS)


def combine(terms,d,powers):
    return np.hstack([terms/d**n for n in powers])


def features(z,levels,price_only=False):
    # Current material, preference and construction signals are the first three entries.
    # Last three non-financial states are inherited schedule, free inventory and current due.
    y = np.column_stack((z[:,:10],z[:,13:16],1-levels[:,1:]))
    d = levels.prod(axis=1,keepdims=True)
    squares = y[:,P]*y[:,Q]
    central = np.column_stack((np.ones(len(z)),y,squares[:,PAIRS]))
    w = combine(central,d,PLAN['common'])
    if price_only:
        return w
    cubic = y[:,A]*y[:,B]*y[:,C]
    return (w,combine(squares[:,REST],d,PLAN['quadratic']),
            combine(cubic,d,PLAN['producer']),combine(cubic,d,PLAN['finance']))


class Corrected(rat.Frozen):
    def __init__(self,parent,weights):
        self.__dict__.update(parent.__dict__)
        require(self.rational and weights.shape==(SIZE,) and np.isfinite(weights).all(),'R26 weights')
        vec = weights.copy()
        vec.setflags(write=False)
        w,q,p,f = np.split(vec,np.cumsum(BASIS)[:-1])
        self.common,self.pairs = w.reshape(CORE,21),q.reshape(-1,2)
        self.producer,self.finance = p,f

    def evaluate(self,z,only_price=False):
        det = rat.evaluate_table(z,self.price_only if only_price else self.tables[0],7)
        levels = 1+(det[:,1:] if only_price else det[:,rat.OWNERS])
        require(float(levels.min())>0,'Nonpositive denominator')
        denom = levels.prod(axis=1,keepdims=True)
        idx = slice(4,5) if only_price else slice(None)
        val = det[:,:1].copy() if only_price else det
        for j,power in enumerate(rat.POWERS,1):
            val += rat.evaluate_table(z,self.tables[j][idx],7-2*j)/denom**power
        if only_price:
            return val+features(z,levels,True)@self.common[:,4:5]
        w,q,p,f = features(z,levels)
        val += w@self.common
        val[:,[8,10]] += q@self.pairs
        val[:,8] += p@self.producer
        val[:,10] += f@self.finance
        return val


def matrix(d,z,levels):
    n = len(d)
    w,q,p,f = features(z.reshape(-1,17),levels.reshape(-1,3))
    def grouped(array):
        return array.reshape(n,9,-1)
    J = np.empty((21*n,SIZE))
    def block(local,phi):
        return np.einsum('nevj,nvk->nekj',local,grouped(phi),optimize=True).reshape(n*21,-1)
    a,b,c,t = np.cumsum(BASIS)
    J[:,:a] = block(d,w)
    J[:,a:b] = block(d[:,:,:,[8,10]],q)
    J[:,b:c] = block(d[:,:,:,8:9],p)
    J[:,c:t] = block(d[:,:,:,10:11],f)
    return J


def matrix_stream(source,meta):
    for start,k in jac.blocks(meta['n']):
        with np.load(source/k,allow_pickle=False) as raw:
            d,z,l,r = (raw[j] for j in ('d','z','levels','r'))
        for i in range(0,len(d),32):
            g = slice(i,i+32)
            yield start+i,r[g],matrix(d[g],z[g],l[g])


def operator(source,meta,cache):
    gram = np.zeros((SIZE,SIZE),order='F')
    raw = np.zeros((meta['n'],21))
    weights = np.ones(21)
    weights[[7,9]] = PLAN['owner_weight']
    tic = monotonic()
    for i,r,a in matrix_stream(source,meta):
        raw[i:i+len(r)] = r
        a.reshape(-1,21,SIZE)[:] *= weights[None,:,None]
        gram = dsyrk(1.,a.T,beta=1.,c=gram,overwrite_c=1)
        np.save(cache,a,allow_pickle=False)
        if i%1440==0:
            print('normal',i,round(monotonic()-tic,1),flush=True)
    scale = np.sqrt(np.diag(gram))
    require(scale.min()>0 and np.isfinite(scale).all(),'Bad linearization')
    scale[:CORE*21].reshape(CORE,21)[:,19:] *= PLAN['portfolio_penalty']
    gram /= scale
    gram /= scale[:,None]
    gram.flat[::SIZE+1] += PLAN['ridge']
    factors = cho_factor(gram,overwrite_a=True)
    def solve(residual):
        rhs = np.zeros(SIZE)
        cache.seek(0)
        i = 0
        while i<len(residual):
            a = np.load(cache,allow_pickle=False)
            n = len(a)//21
            rhs -= a.T@(weights*residual[i:i+n]).ravel()
            i += n
        require(i==len(residual),'Missing rows')
        return cho_solve(factors,rhs/scale)/scale
    return raw,solve


def stats(raw):
    a = np.max(abs(raw),axis=1)
    return dict(peak=float(a.max()),n_over=int(np.sum(a>1e-8)),p99=float(np.quantile(a,.99)),
                per_condition=np.max(abs(raw),axis=0).tolist())


def train(base,source,derivatives,out,resume):
    tic = monotonic()
    x,probe,design = nodes.inputs(base,source)
    meta = jac.verify(source,derivatives)
    scope = dict(sha256_lf=fingerprints(FILES),plan=PLAN,design=digest(source/'design.json'),
                 cache=digest(derivatives/'index.json'),weight=digest(nodes.weight(base)),
                 basis=list(BASIS),n=len(x),probe=len(probe))
    if not resume:
        private_directory(out)
        write_json(out/'start.json',scope)
    else:
        require(read(out/'start.json')==scope and not (out/'freeze.json').exists(),'Wrong restart')
    print('system',len(x),SIZE,flush=True)
    report = []
    coef = np.zeros(SIZE)
    with tempfile.TemporaryFile(mode='w+b',dir=out) as cache:
        raw,solve = operator(derivatives,meta,cache)
        print('start',stats(raw)['peak'],round(monotonic()-tic,1),flush=True)
        gc.collect()
        m,prior = nodes.load(base)
        for step in range(1,PLAN['steps']+1):
            key = out/f'step{step}.npz'
            if resume and key.exists():
                row = read(key.with_suffix('.json'))
                require(row['digest']==digest(key),'Checkpoint integrity')
                with np.load(key,allow_pickle=False) as t:
                    coef,raw = t['coef'],t['r']
            else:
                delta = solve(raw)
                coef += delta
                f = Corrected(prior,coef)
                parts = []
                for i in range(0,len(x),12):
                    parts.append(jac.raw(f,x[i:i+12]))
                    if i%1200==0:
                        print('iterate',step,i,round(monotonic()-tic,1),flush=True)
                raw = np.vstack(parts)
                checks = np.vstack([jac.raw(f,probe[i:i+12]) for i in range(0,len(probe),12)])
                require(np.isfinite(raw).all() and np.isfinite(checks).all(),'Training failed')
                with key.open('xb') as stream:
                    np.savez(stream,coef=coef,r=raw,probe=checks)
                row = dict(step=step,digest=digest(key),training=stats(raw),development=stats(checks),
                           update=float(abs(delta).max()))
                write_json(key.with_suffix('.json'),row)
            report.append(row)
            print('step',step,row['training']['peak'],row['development']['peak'],flush=True)
            require(scope['sha256_lf']==fingerprints(FILES),'Training inputs changed')
    file = out/'policy.npy'
    with file.open('xb') as stream:
        np.save(stream,coef,allow_pickle=False)
    write_json(out/'freeze.json',dict(**scope,policy=digest(file),steps=report,
                                      numpy=np.__version__,scipy=scipy.__version__))


def load(base,folder):
    v = read(folder/'freeze.json')
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['basis']==list(BASIS) and v['weight']==digest(nodes.weight(base))
            and digest(folder/'policy.npy')==v['policy'] and len(v['steps'])==PLAN['steps'],'Frozen file')
    m,parent = nodes.load(base)
    return m,Corrected(parent,np.load(folder/'policy.npy',allow_pickle=False)),v


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','derivatives','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    train(**vars(cli.parse_args()))
