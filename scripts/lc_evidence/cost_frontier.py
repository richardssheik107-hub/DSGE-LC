"""Necessary moment inequalities for any contemporaneous reweighting of fixed impulses.

A shared supporting plane covers mixtures of nonnegative path covariances across
designs. Cutting planes select coefficients; every final inequality is evaluated
by full eigenvalue problems independently of the optimizing LP.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import eigvalsh

from . import cost_review as cr
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_cost_frontier_20261220.json'
FILES = [*cr.FILES,cr.OUT,Path(__file__).resolve()]
PLAN = dict(forms=['pp','kk','pl','pq','lq'], sets={
    'original':['pp','kk','pl'], 'no_capacity':['pp','pl','pq','lq'],
    'now':['pp','kk','pl','pq'], 'lag':['pp','kk','pl','lq'],
    'joint':['pp','kk','pl','pq','lq']},
    count=3456, tolerance=1.e-7, max_rounds=80, add=24, safety=1.e-8,
    note='Three real shock coordinates; same covariance at each date, no cross-date news. '
         'The weights are diagnostic and chosen after seeing the full window. '
         'Stationary covariance relaxation of fixed policies, no re-solve or statistical test.')


def forms(x):
    p,l,q,k = (x[:4]-x[:4].mean(axis=1,keepdims=True)).reshape(4,-1,3)
    def inner(a,b):
        c = a.T@b
        return (c+c.T)/2.
    return np.stack([inner(p,p),inner(k,k),inner(p,l),inner(p,q),inner(l,q),inner(q,q)])


def whiten(g):
    require(np.isfinite(g).all() and g.ndim==4 and g.shape[1:]==(6,3,3),'Gram layout')
    require(np.all(np.linalg.eigvalsh(g[:,-1])[:,0]>1.e-18),'Degenerate output')
    inv = np.linalg.inv(np.linalg.cholesky(g[:,-1]))
    w = inv[:,None]@g@inv[:,None].swapaxes(-2,-1)
    require(np.max(abs(w[:,-1]-np.eye(3)))<1.e-10,'Whitened denominator')
    return (w[:,:-1]+w[:,:-1].swapaxes(-2,-1))*.5


def box():
    t,lim = cr.targets()
    def product(a,b):
        out = np.outer(t[a],t[b])
        return [out.min(),out.max()]
    return np.array([lim['price_variance'],[0.,lim['capacity_limit']**2],lim['cov'],
                     product('P','now_Q'),product('lag','lag_Q')])


def certify(w,b,c):
    lower = float(np.minimum(c*b[:,0],c*b[:,1]).sum())
    top = np.linalg.eigvalsh(np.einsum('a,maij->mij',c,w))[:,-1]
    return lower,top


def plane(w,b):
    # The model side is a support function over designs and unit directions.
    n = w.shape[1]
    cuts = w.mean(0).diagonal(axis1=-2,axis2=-1).T
    for i in range(PLAN['max_rounds']):
        a = np.column_stack((cuts-b[:,0],b[:,1]-cuts,np.ones(len(cuts))))
        res = linprog(np.r_[np.zeros(2*n),-1.],A_ub=np.vstack([a,np.r_[np.ones(2*n),0.]]),
                      b_ub=np.r_[np.zeros(len(a)),1.],bounds=(0.,None),method='highs',
                      options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        require(res.success,'Supporting LP')
        c = res.x[:n]-res.x[n:2*n]
        lo,top = certify(w,b,c)
        if res.x[-1]-(lo-top.max())<=PLAN['tolerance']:
            break
        at = np.argsort(-top)[:PLAN['add']]
        v = np.linalg.eigh(np.einsum('a,maij->mij',c,w[at]))[1][:,:,-1]
        more = np.einsum('mi,maij,mj->ma',v,w[at],v)
        cuts = np.vstack((cuts,more))
    require(lo-top.max()<=res.x[-1]+1.e-7,'Support ordering')
    return c,float(res.x[-1]),i+1


def load(e):
    archives,src = cr.archived(e)
    old = cr.validate(read(cr.OUT))
    require(src==old['source'],'Calendar archive')
    gram = []
    for group in archives:
        for item,path,_ in group:
            require('error' not in item and item['minimum']>0 and item['pulse']==digest(path),'Lineage')
            x,_ = cr.p.replay(np.load(path,allow_pickle=False),item['case'],cr.PLAN['clock'])
            gram.append(forms(x))
    require(len(gram)==PLAN['count'],'Grid')
    return np.stack(gram)


def score(g,w,b,subset):
    at = [PLAN['forms'].index(k) for k in subset]
    z,upper,n = plane(w[:,at],b[at])
    c = np.zeros(len(b))
    c[at] = z
    lower,top = certify(w,b,c)
    raw = np.einsum('a,maij->mij',c,g[:,:-1])
    # Check in original coordinates, without the Cholesky transform.
    other = np.array([eigvalsh(a,v)[-1] for a,v in zip(raw,g[:,-1],strict=True)])
    err = float(abs(other-top).max())
    require(err<1.e-9,'Generalized eigenvalues')
    return dict(weights=c.tolist(),market_floor=lower,model_upper=float(top.max()),
                gap=float(lower-top.max()),lp_upper=upper,iterations=n,
                argmax=int(top.argmax()),crosscheck=err),top


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['fits'])==list(PLAN['sets']),'Design')
    t = box()
    require(np.array_equal(v['targets'],t),'Target')
    for name,x in v['fits'].items():
        c = np.array(x['weights'])
        require(c.shape==(5,) and np.sum(abs(c))<=1+1.e-8 and 1<=x['iterations']<=PLAN['max_rounds']
                and 0<=x['argmax']<PLAN['count'] and 0<=x['crosscheck']<1.e-9,'Plane')
        require(all(a==0 or k in PLAN['sets'][name] for k,a in zip(PLAN['forms'],c,strict=True)),'Scope')
        close(np.minimum(t[:,0]*c,t[:,1]*c).sum(),x['market_floor'],1.e-10)
        close(x['gap'],x['market_floor']-x['model_upper'],1.e-10)
        require(x['gap']<=x['lp_upper']+PLAN['tolerance'],'LP')
    return v


def run(e,out):
    private_directory(out)
    g,b = load(e),box()
    w = whiten(g)
    ref = cr.validate(read(cr.OUT))['summary']
    _,fixed = certify(w,b,np.array([-.1,-.1,1.,0.,0.]))
    fits = {}
    ledger = [dict(index=i,original=f) for i,f in enumerate(fixed)]
    for i,r in enumerate(cr.PLAN['rules']):
        close(max(fixed[i*1152:(i+1)*1152]),ref[r]['total']['span']['ceiling'][1],1.e-9)
    for k,subset in PLAN['sets'].items():
        fits[k],values = score(g,w,b,subset)
        for row,z in zip(ledger,values,strict=True):
            row['upper_'+k] = z
        print(k,fits[k]['gap'],fits[k]['weights'],flush=True)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),targets=b.tolist(),fits=fits)
    return finish(out,validate(v),{'bounds.csv':ledger})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
