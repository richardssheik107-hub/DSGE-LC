"""Train each interaction design from its own high-order coefficients using only synthetic states."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_adjust as ja, stock_project as sp
from .record import (check_hashes, digest, fingerprints, private_directory, read, require, write_json)

fp,gp = sp.fp,sp.gp
FILES = list(dict.fromkeys([*ja.FILES,*sp.FILES,Path(__file__).resolve()]))
PLAN = dict(training=gp.PLAN,degree=6,seed=fp.PLAN['seed'],labels=ja.LABELS,
            dimensions=[64,96],excluded=8,policies='one projection per design; no validation rows')


def outputs(root,s,label):
    return ja.location(root,s,label)/'order6.npz',root/'fit'/f's{s}_{label}'


def series(root,s,label):
    require(label in ('plus','minus'),'Existing G6 supplies the zero-interaction control')
    e = ja.engine(s,label)
    file,_ = outputs(root,s,label)
    m = e.load(file)
    rec = read(file.with_suffix('.json'))
    require(rec['case']==e.CASE and rec['order']==6 and
            [i['degree'] for i in rec['history']]==list(range(2,7)),'All orders')
    ja.sr.check(m,s)
    return e,m,fp.a.prior.pa.qp.frozen_class(e),rec['policy_sha256']


def train(root,s,label):
    e,m,wrapper,sha = series(root,s,label)
    src,out = outputs(root,s,label)
    private_directory(out)
    f = wrapper(m,False)
    tape = fp.tapes()
    n,T = tape.shape
    require([n,T]==PLAN['dimensions'] and gp.PLAN['burn']==PLAN['excluded'],'Training schedule')
    x = np.tile(m.base,(n,1))
    x[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    dates = []
    for t in range(T):
        y,u,v,r = fp.draw(m,f,x,e.KEEP)
        dates.append((x.copy(),u,v,r))
        if t+1<T:
            x = y[np.arange(n),tape[:,t+1]]
        if (t+1)%12==0:
            print(s,label,t+1,abs(r).max(),flush=True)
    states,u,v,r = [np.vstack(a) for a in zip(*dates,strict=True)]
    inp = out/'training.npz'
    with inp.open('xb') as stream:
        np.savez_compressed(stream,tape=tape,states=states,now=u,after=v,errors=r)
    skip = PLAN['excluded']*n
    u,v,r = u[skip:],v[skip:],r[skip:,fp.KEEP]
    obj = e.Jets()
    np.testing.assert_array_equal(obj.policy.real[0],m.real[0])
    P = gp.directions(u,m.real[0])
    A = gp.basis(u@P)
    B = sum(gp.basis(v[:,i]@P)/v.shape[1] for i in range(v.shape[1]))
    beta,metrics = gp.correction(A,B,r,obj.b,obj.d)
    require(digest(src)==sha and np.isfinite(beta).all() and
            A.shape==(5632,442) and beta.shape==(442,24),'Projection')
    dst = out/'rule.npz'
    with dst.open('xb') as stream:
        np.savez_compressed(stream,proj=P,beta=beta)
    write_json(out/'metadata.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,case=e.CASE,
               policy=sha,correction=digest(dst),sample=digest(inp),metrics=metrics))
    print(s,label,sha,metrics,flush=True)


def load(base,old,root,s,label):
    if label=='separate':
        with ja.sr.design(s):
            m,f,info = sp.load(base,old,s,6)
        return m,f,info
    e,m,wrapper,sha = series(root,s,label)
    _,out = outputs(root,s,label)
    rec = read(out/'metadata.json')
    check_hashes(rec,FILES)
    require(rec['plan']==PLAN and rec['policy']==sha and rec['case']==e.CASE and
            rec['sample']==digest(out/'training.npz') and
            rec['correction']==digest(out/'rule.npz'),'Policy origin')
    with np.load(out/'rule.npz',allow_pickle=False) as bank:
        P,beta = bank['proj'],bank['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Frozen(wrapper):
        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            a = gp.basis(z[:,:-1]@P)
            if only_price:
                v += a@beta[:,4:5]
            else:
                v[:,:m.npositive] += a@beta
            return v
    return m,Frozen(m,False),rec


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--s',type=int,choices=ja.FACTORS,required=True)
    p.add_argument('--label',choices=('plus','minus'),required=True)
    p.add_argument('--root',type=Path,required=True)
    a = p.parse_args()
    train(a.root,a.s,a.label)
