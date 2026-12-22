"""Generate only synthetic collocation points from the frozen polynomial, never its audit paths."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_audit as a
from .record import close, digest, fingerprints, private_directory, require, write_json

FILES = list(dict.fromkeys([*a.FILES,Path(__file__).resolve()]))
PLAN = dict(seed=202612235171,paths=64,months=96,method='32 independent sign tapes and the antithetic partners',
            reserved=[a.PLAN['seed'],a.PLAN['second_seed'],202612231506],
            cases=[k for k in a.fj.CASES if k.startswith('same_all')],order=6)
KEEP = np.r_[0:11,13:26]


def coordinates(m,x,spot,idx):
    """Input to the control functions at actual settled wealth, including any raw reserve."""
    z = (x-m.base)/m.widths
    k = x[:,6]+x[:,9:11]@m.p.ramp_weights
    z[:,6] = m.k0*(1-m.k0/k)/m.widths[6]
    z[:,12:14] += ((spot-x[:,16])[:,None]*x[:,14:16]
                    -(spot-m.base[16])[:,None]*m.base[14:16])/m.widths[12:14]
    return z[:,idx]


def tapes():
    require(PLAN['seed'] not in PLAN['reserved'],'No validation tape')
    u = np.random.default_rng(PLAN['seed']).integers(0,16,size=(PLAN['paths']//2,PLAN['months']))
    return np.vstack((u,15-u))


def draw(m,f,x,idx):
    z = f(x)
    advance = m.successors(x,z)
    y = advance.reshape(-1,m.ns)
    child = f(y)
    group = {k:v.reshape(len(x),16,*v.shape[1:]) for k,v in child.items()}
    res = m.conditions(x,z,group,True).reshape(len(x),26)
    current = coordinates(m,x,z['spot'],idx)
    after = coordinates(m,y,child['spot'],idx).reshape(len(x),16,len(idx))
    close(abs(after[:,::2]-after[:,1::2]).max(),0.,1.e-11)
    require(np.isfinite(res).all() and min(z['consumption'].min(),child['consumption'].min())>0.,
            'Training domain')
    return advance,current,after[:,::2],res


def generate(root,key,out):
    private_directory(out)
    path = root/key/'order6.npz'
    m,wrapper,sha = a.load_policy(key,path,6)
    eng = a.fj.engine(key)
    f = wrapper(m,False)
    seq = tapes()
    n,N = seq.shape
    x = np.tile(m.base,(n,1))
    x[:,:4] += m.eps[seq[:,0]]*m.p.shock_scales
    states,cases,values,neighbors = [],[],[],[]
    for t in range(N):
        y,c,d,r = draw(m,f,x,eng.KEEP)
        states.append(x.copy())
        cases.append(c)
        values.append(r)
        neighbors.append(d)
        if t+1<N:
            x = y[np.arange(n),seq[:,t+1]]
        if (t+1)%12==0:
            print(t+1,np.max(abs(r)),flush=True)
    file = out/'projection.npz'
    with file.open('xb') as fp:
        np.savez_compressed(fp,tapes=seq,states=np.vstack(states),now=np.vstack(cases),
                            after=np.vstack(neighbors),errors=np.vstack(values))
    require(sha==digest(path),'Frozen inputs')
    write_json(out/'metadata.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),key=key,policy=sha,
                                       sample=digest(file)))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--key',choices=PLAN['cases'],required=True)
    args = p.parse_args()
    generate(args.root,args.key,args.out)
