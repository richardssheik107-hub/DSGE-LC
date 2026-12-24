"""One global projection built from the ratio representation of T6; no observed/test input."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_tail as ft, joint_policy as jp
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

FILES = list(dict.fromkeys([*ft.FILES,*jp.FILES,Path(__file__).resolve()]))
fp,gp = jp.fp,jp.gp
PLAN = dict(base=jp.PLAN,powers=ft.PLAN['powers'],owners=ft.PLAN['owners'],
            source='Same signs and anchor as T6 training. Simulate afresh under R6. No previous correction.',
            experiment='Apply one Schur projection to R6, evaluate the resulting rule at both dates.')


def series(base,old,root,s,label):
    if label=='separate':
        with jp.ja.sr.design(s):
            e,m,_,sha = jp.sp.policy(base,old,s,6)
    else:
        e,m,_,sha = jp.series(root,s,label)
    return e,m,ft.make_rule(e,m),sha


def location(root,s,label):
    return root/'ratio'/f's{s}_{label}'


def train(base,old,root,s,label):
    out = location(root,s,label)
    private_directory(out)
    e,m,f,sha = series(base,old,root,s,label)
    table = ft.tables(f)
    tape = fp.tapes()
    n,T = tape.shape
    x = np.tile(m.base,(n,1))
    x[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    items = []
    for t in range(T):
        next_state,u,v,r = fp.draw(m,f,x,e.KEEP)
        items.append((x,u,v,r))
        if t<T-1:
            x = next_state[np.arange(n),tape[:,t+1]]
        if (t+1)%12==0:
            print(s,label,t+1,float(abs(r).max()),flush=True)
    states,u,v,r = [np.vstack(a) for a in zip(*items,strict=True)]
    file = out/'training.npz'
    with file.open('xb') as f0:
        np.savez_compressed(f0,states=states,tape=tape,now=u,after=v,errors=r)
    b = jp.PLAN['excluded']*n
    u,v,r = u[b:],v[b:],r[b:,fp.KEEP]
    with jp.ja.sr.design(s):
        obj = e.Jets()
    np.testing.assert_array_equal(m.real[0],obj.policy.real[0])
    P = gp.directions(u,m.real[0])
    A = gp.basis(u@P)
    B = sum(gp.basis(v[:,i]@P)/v.shape[1] for i in range(v.shape[1]))
    coef,stats = gp.correction(A,B,r,obj.b,obj.d)
    require(ft.tables(f)==table and A.shape==(5632,442) and coef.shape==(442,24)
            and np.isfinite(coef).all(),'Training signature')
    dst = out/'rule.npz'
    with dst.open('xb') as h:
        np.savez_compressed(h,proj=P,beta=coef)
    write_json(out/'metadata.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),s=s,label=label,
               policy=sha,ratio=table,conversion=f.meta,correction=digest(dst),
               sample=digest(file),metrics=stats))
    print(stats,flush=True)


def load(base,old,root,s,label):
    e,m,f,sha = series(base,old,root,s,label)
    src = location(root,s,label)
    info = read(src/'metadata.json')
    check_hashes(info,FILES)
    require(info['plan']==PLAN and info['policy']==sha and ft.tables(f)==info['ratio'] and
            info['correction']==digest(src/'rule.npz') and info['sample']==digest(src/'training.npz') and
            info['s']==s and info['label']==label,'Frozen ratio rule')
    with np.load(src/'rule.npz',allow_pickle=False) as b:
        P,beta = b['proj'],b['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Frozen(type(f)):
        def __init__(self):
            self.__dict__.update(vars(f))

        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            correction = gp.basis(z[:,:-1]@P)
            if only_price:
                v += correction@beta[:,4:5]
            else:
                v[:,:m.npositive] += correction@beta
            return v
    return m,Frozen(),info


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','old','root'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--s',type=int,choices=jp.ja.FACTORS,required=True)
    p.add_argument('--label',choices=jp.ja.LABELS,required=True)
    a = p.parse_args()
    train(a.base,a.old,a.root,a.s,a.label)
