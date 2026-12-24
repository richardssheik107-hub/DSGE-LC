"""First-order population cross-products over 21 changes. No equilibrium distribution refit."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import joint_adjust as ja, reported_market as rm
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_moment_span_20261225.json'
FILES = list(dict.fromkeys([*rm.FILES,rm.OUT,*ja.FILES,Path(__file__).resolve()]))
LABELS = ['pp','qq','pq','bb','bp','bq','ip','iq','ib','i_q_next','p_p_next','q_q_next','b_p_next']
BLOCKS = {'real':[1,2],'quotes':list(range(1,6)),'goods':list(range(1,10)),'dynamic':list(range(1,13))}
PLAN = dict(terms=LABELS,blocks=BLOCKS,starts=rm.PLAN['starts'],months=21,
            arms=['separate','plus','minus'],factors=[4,1],cover=[[0,0],[0,1],[1,0],[1,1]],
            tolerance=1.e-7,rounds=36,
            scope='Linear response at original risk holdings; arbitrary contemporaneous innovation '
                  'covariance, no serial correlation; current anchor and no added real shocks.',
            datasets=['primary','clock','envelope'])


def native(s,label):
    e = ja.engine(s,label)
    engine = e.Coordinates()
    m = engine.policy
    R = m.real[0]
    scale = m.positive_anchor
    np.testing.assert_allclose(R[4]@engine.trans,R[5],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(scale[[0,4,5]],[m.c0.q,m.c0.spot,m.c0.spot],atol=1.e-12,rtol=0.)
    # A one-time shock at date zero. Later innovations integrate to zero in this derivative only.
    X = np.eye(m.dim,3)*engine.shock[:3]
    seq = []
    for j in range(max(PLAN['starts'])+22):
        control = R@X
        seq.append(control[[4,0,5,17,2]])
        X = engine.trans@X
    impulses = np.stack(seq)
    p,q,f,I,c = impulses.transpose(1,0,2)
    np.testing.assert_allclose(p[1:],f[:-1],atol=2.e-11,rtol=0.)
    free = scale[17]-m.qref
    require(free>0. and abs(free-m.base[18])<1.e-12 and
            abs(m.base[5]-scale[2])<1.e-12 and abs(engine.shock[3])<1.e-15,'Anchor')
    E = scale[2]*.25/.99
    pre = np.vstack((np.zeros((1,3)),c[:-1]))
    cases = []
    for a,b in PLAN['cover']:
        stock = (scale[17]*I+E*(a*.75*c+b*.25*pre))/(free+E*(a*.75+b*.25))
        cases.append(np.stack((p,q,stock,f-p),axis=1))
    return np.array(cases)


def moments(panel,lo,hi):
    # panel has dates x innovation dates x variables x shock directions.
    p,q,i,b = panel.transpose(2,0,1,3)
    fields = [(p,p),(q,q),(p,q),(b,b),(b,p),(b,q),(i,p),(i,q),(i,b),
              (i[lo],q[hi]),(p[lo],p[hi]),(q[lo],q[hi]),(b[lo],p[hi])]
    out = []
    for u,v in fields:
        a,c = [x-x.mean(0,keepdims=True) for x in (u,v)]
        g = (a.reshape(-1,u.shape[2]).T@c.reshape(-1,v.shape[2]))/(len(a)-1)
        out.append((g+g.T)/2)
    return np.stack(out)


def operators(impulse,start):
    T = start+22
    h = np.arange(start,T)[:,None]-np.arange(T)
    levels = impulse[h.clip(min=0)]*(h>=0)[:,:,None,None]
    y = levels[1:].copy()
    y[:,:,:3] -= levels[:-1,:,:3]
    t = np.arange(20)
    return moments(y,t,t+1)


def native_cases():
    result = []
    for s in PLAN['factors']:
        for label in PLAN['arms']:
            impulse = native(s,label)
            for a,b in enumerate(impulse):
                for start in PLAN['starts']:
                    result.append(operators(b,start))
            print(s,label,len(result),flush=True)
    return np.stack(result)


def market(data):
    collection = []
    for k,x in data.items():
        for dt in [-1,*range(22)]:
            i = np.arange(21)
            if dt>=0:
                i = i[(i!=dt)&(i+1!=dt)]
            lo = np.flatnonzero(np.diff(i)==1)
            g = moments(x[i,None,:,None],lo,lo+1)[:,0,0]
            collection.append((k,dt,g/g[0]))
    return {tag:np.stack([g for key,j,g in collection if tag=='envelope' or
                          (j==-1 and (tag=='clock' or key==rm.PLAN['primary']))]) for tag in PLAN['datasets']}


def standardize(G):
    # B' G_pp B = identity for every design. Each standardized rank-one direction carries a unit of price variance.
    require(np.linalg.eigvalsh(G[:,0]).min()>1.e-19 and np.linalg.cond(G[:,0]).max()<1.e9,'Price variance')
    B = np.linalg.inv(np.linalg.cholesky(G[:,0]))
    M = B[:,None]@G@B[:,None].transpose(0,1,3,2)
    np.testing.assert_allclose(M[:,0],np.broadcast_to(np.eye(3),M[:,0].shape),atol=1.e-11,rtol=0.)
    return .5*(M+M.transpose(0,1,3,2))


def separate(M,Y,indices,kind):
    # Search an L1-bounded linear contrast. Only a directly checked positive lower bound counts.
    G,V = M[:,indices],Y[:,indices]
    d = len(indices)
    points = np.diagonal(G,axis1=2,axis2=3).transpose(0,2,1).reshape(-1,d)
    points = np.unique(np.round(points,13),axis=0)
    best = dict(lower=0.,weight=np.zeros(d).tolist(),sim=0.,emp=0.,iteration=0)
    history = []
    for it in range(PLAN['rounds']):
        rows = np.vstack((np.c_[-points,points,np.ones(len(points)),np.zeros(len(points))],
                          np.c_[V,-V,np.zeros(len(V)),-np.ones(len(V))],
                          np.r_[np.ones(2*d),0.,0.]))
        sol = linprog(np.r_[np.zeros(2*d),-1.,1.],A_ub=rows,
                      b_ub=np.r_[np.zeros(len(rows)-1),1.],
                      bounds=[(0,None)]*(2*d)+[(None,None)]*2,method='highs')
        require(sol.success,'Finite contrast problem')
        w = sol.x[:d]-sol.x[d:2*d]
        w /= max(1.,np.linalg.norm(w,1))
        g = np.einsum('j,njkl->nkl',w,G)
        e,u = np.linalg.eigh(g)
        eigen = e[:,0] if kind=='any' else np.diagonal(g,axis1=1,axis2=2).min(1)
        low,high = float(eigen.min()),float((V@w).max())
        gap = low-high
        history.append(dict(iteration=it+1,cuts=len(points),lp=float(-sol.fun),checked=gap))
        if gap>best['lower']:
            best = dict(weight=w.tolist(),lower=gap,sim=low,emp=high,iteration=it+1)
        if kind=='diagonal' or -sol.fun-best['lower']<PLAN['tolerance']:
            break
        ids = np.flatnonzero(eigen<sol.x[-2]-1.e-9)
        if not len(ids):
            break
        new = np.einsum('ni,njik,nk->nj',u[ids,:,0],G[ids],u[ids,:,0])
        points = np.vstack([points,np.unique(np.round(new,13),axis=0)])
    return dict(best,separated=bool(best['lower']>PLAN['tolerance']),iterations=it+1),history


def diagonal(G):
    # Independent variances in the native shock coordinates, not whitened coordinates.
    D = np.diagonal(G,axis1=2,axis2=3)
    return np.eye(3)*(D/D[:,0:1])[:,:,None,:]


def study(args):
    private_directory(args.out)
    obs,_ = rm.instruments(args.base,args.added,args.links,args.new)
    inputs = market(obs)
    G = native_cases()
    saved = args.out/'operators.npz'
    with saved.open('xb') as file:
        np.savez_compressed(file,raw=G,**inputs)
    cases,details = [],[]
    for kind,M in [('diagonal',diagonal(G)),('any',standardize(G))]:
        for tag,Y in inputs.items():
            for block,idx in BLOCKS.items():
                key = dict(mode=kind,market=tag,block=block)
                r,trace = separate(M,Y,idx,kind)
                cases.append(dict(key,**r))
                details.extend(dict(key,**h) for h in trace)
                print(kind,tag,block,r['lower'],r['iterations'],flush=True)
    return finish(args.out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),operators=digest(saved),
                 dimensions=list(G.shape),rows={k:len(u) for k,u in inputs.items()},cases=cases),
                 {'search.csv':details})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['rows']==dict(primary=1,clock=28,envelope=644) and
            v['dimensions']==[96,13,3,3] and len(v['cases'])==24,'Study size')
    for r in v['cases']:
        require(len(r['weight'])==len(BLOCKS[r['block']]) and np.linalg.norm(r['weight'],1)<1.000000001 and
                abs(r['lower']-r['sim']+r['emp'])<1.e-11 and
                r['separated']==(r['lower']>PLAN['tolerance']),'Separation')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','added','links','new','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(study(a))
    if a.publish:
        write_json(OUT,v)
