"""Check price/volume moments and zero-sum futures exposure under one common risk mix.

The LP uses expected centered products, never correlations averaged over paths.
Only the *announcement* component can pay out unexpectedly on an old contract.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import feed_response as fr, position_capacity as cap, contract_hedge as ch
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,
                     read,require,write_json)

qa,lr = fr.qa,ch.lr
OUT = VERIFY/'lc_evidence_feed_frontier_20261223.json'
FILES = list(dict.fromkeys([*fr.FILES,fr.OUT,cap.OUT,Path(ch.__file__).resolve(),Path(__file__).resolve()]))
TYPES = fr.SHOCKS
GROUP = dict(all=list(range(83)),
             early=[i for i,t in enumerate(TYPES) if i<3 or int(t.split('/')[-2])>0],
             no_equipment=fr.GROUPS['ore'],no_ore=fr.GROUPS['equipment'])
SETS = dict(volume=[qa.Q,qa.PQ],routes=[qa.Q,qa.PQ,qa.R],
            warehouse=[qa.Q,qa.PQ,qa.R,qa.PS],basis=[qa.Q,qa.PQ,qa.R,qa.PB],
            joint=[qa.Q,qa.PQ,qa.R,qa.PS,qa.PB,qa.QS])
PLAN = dict(news=TYPES,indices=GROUP,targets=SETS,dates=qa.PERIODS,data='common_last',
            capacity=['free','max','median','min'],tol=2.e-8,
            statement='Necessary local bounds only. No calibration. Each sample is assessed independently. '
                      'Exposure ceilings refer to the same 15 months in both exercises.')


def terms(a,v,y):
    """Remove the existing settlement transfer and price the new common book."""
    m = a.m
    p = np.delete(y[0,:,0],3)*m.c0.spot
    load = np.delete(v[0,:,m.ns+8:m.ns+11],3,axis=0).T
    gamma = -np.array(m.p.gamma[1:])[:,None]
    cash = gamma*a.G[8:11,12:14]/m.scale[12:14]
    kernel = gamma*load-np.outer(cash@a.hedge[:2],p)
    H = -np.linalg.solve(cash[1:]-cash[0],kernel[1:]-kernel[0])*p/m.c0.q
    H = np.vstack([H,-H.sum(0)])
    r = p**2
    require(np.all(gamma==gamma[0]) and abs(y[:-1,:,4]-y[1:,:,0]).max()<1.e-10 and
            abs(a.G[4,12:14]).max()<1.e-10 and abs(y[:,3]).max()<1.e-10,'Innovation and neutrality')
    close(abs(H[:,:3].sum(1)/r[:3].sum()-a.hedge/m.c0.q).max(),0.,1.e-8)
    return r,H


def rows(g,target,ids):
    """Variance errors in target variance units, covariance in target SD products."""
    scale = np.sqrt(target[qa.Q])
    norms = {qa.Q:target[qa.Q],qa.PQ:scale,qa.R:target[qa.R],qa.PS:np.sqrt(target[qa.S]),
             qa.PB:np.sqrt(target[qa.B]),qa.QS:scale*np.sqrt(target[qa.S])}
    return (g[:,ids].T/g[:,0]-target[ids,None])/np.array([norms[k] for k in ids])[:,None]


def result(c,A,b,E,d):
    sol = linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=d,bounds=(0.,None),method='highs-ds',
                  options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
    require(sol.success,sol.message)
    return dict(x=sparse(sol.x),u=sol.ineqlin.marginals.tolist(),w=sol.eqlin.marginals.tolist(),
                value=float(sol.fun))


def sparse(x):
    return {str(i):float(x[i]) for i in np.flatnonzero(x)}


def assess(sol,c,A,b,E,d):
    x = np.zeros(len(c))
    for i,v in sol['x'].items():
        x[int(i)] = v
    u,w = np.asarray(sol['u']),np.asarray(sol['w'])
    require(np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(w).all(),'Finite certificate')
    gap = max(0.,float(-x.min()),float((A@x-b).max()),float(np.max(abs(E@x-d))),
              float(u.max()),float((A.T@u+E.T@w-c).max()),abs(float(c@x-b@u-d@w)),
              abs(float(c@x)-sol['value']))
    require(gap<PLAN['tol'],'Primal and dual')
    return x,gap


def assembled(eq,C,v,ceiling):
    # x sums to 1. x_j is the share of centered P variance; last column bounds moment error.
    mat = np.vstack([eq,-eq])
    A = np.column_stack([mat,-np.ones(len(mat))])
    if ceiling is not None:
        Z = np.vstack([C,-C])-ceiling*v
        A = np.vstack([A,np.column_stack([Z,np.zeros(len(Z))])])
    return (np.r_[np.zeros(len(v)),1.],A,np.zeros(len(A)),np.r_[np.ones(len(v)),0.][None],np.ones(1))


def exact(eq,C,v):
    # Normalize instead by one-period surprise variance. Exact zero moment constraints are homogeneous.
    B = np.vstack([C,-C])
    A = np.column_stack([B,-np.ones(6)])
    M = np.vstack([v,eq])
    E = np.column_stack([M,np.zeros(len(M))])
    return np.r_[np.zeros(len(v)),1.],A,np.zeros(6),E,np.r_[1.,np.zeros(len(eq))]


def verify(a,exposure,weights,y0):
    """Reprice all 83 columns from the linear system at a different clearing portfolio."""
    m = a.m
    pos = exposure[:2]*m.c0.q
    s = lr.solve_linear(m,pos)
    a.center[m.hslice] = pos
    a.hedge = np.r_[pos,-pos.sum()]
    a.G,a.T = s['policy'],s['transition']
    a.J = j = dict(s['derivatives'])
    j.update(a.differentials())
    a.H = j['fxp']+j['fyp']@a.G
    a.L = j['fy']+a.H@j['ty']
    z,y = fr.solve(a,fr.derivatives(a),fr.forcing())
    price = np.delete(y[0,:,0],3)*m.c0.spot
    kc = np.delete(z[0,:,m.ns+8:m.ns+11],3,axis=0).T * -np.array(m.p.gamma[1:])[:,None]
    cov = kc@(price*weights)
    slack = m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(pos.sum())
    # Ignore individual agents' consumption transfers, not any physical/price outcome.
    quality = dict(cov=float(abs(cov-cov[0]).max()),response=float(abs(y-y0).max()),
                   surprise=float(abs((price**2)@weights-1.)),slack=float(slack),
                   linear=float(s['linear_equation_max_residual']))
    quality_check(quality)
    return quality


def quality_check(q):
    require(max(q[k] for k in ['linear','cov','response','surprise'])<PLAN['tol'] and
            q['slack']>0.,'Re-solved exposure')

def universe(groups):
    for label in groups:
        for target in SETS if label=='all' else ['volume','routes']:
            yield label,target


def prepare(w,key,stock,source):
    g = np.array(source['cases'][key]['windows'][w]['moments'])
    t = np.array(stock['sessions'][w][PLAN['data']][-1])
    return g,t


def compile_window(record,g):
    H,r = np.array(record['H']),np.array(record['r'])
    C,v = H/g[:,0],r/g[:,0]
    require(np.isfinite(C).all() and np.isfinite(v).all() and v.min()>0.,'Price direction')
    return C,v


def window(record,g,t,limits,ref=None,a=None,y0=None):
    init = ref is None
    C,v = compile_window(record,g)
    ans = {k:{} for k in GROUP} if init else ref
    err = 0.
    require(list(ans)==list(GROUP),'Groups')
    for name,target in universe(GROUP):
        take = GROUP[name]
        cols = SETS[target]
        eq = rows(g,t,cols)[:,take]
        U,V = C[:,take],v[take]
        if init:
            ans[name][target] = dict(errors={},exact=None)
        line = ans[name][target]
        for label,level in limits.items():
            prob = assembled(eq,U,V,level)
            if init:
                line['errors'][label] = result(*prob)
            s = line['errors'][label]
            vec,gap = assess(s,*prob)
            err = max(err,gap)
            weights = vec[:-1]
            if level is not None:
                require(abs(U@weights).max()<level*(V@weights)+PLAN['tol'],'Capacity ceiling')
        scores = [line['errors'][q]['value'] for q in limits]
        require(min(np.diff(scores))>=-PLAN['tol'],'Nested limits')
        if scores[0]>PLAN['tol']:
            require(line['exact'] is None,'No exact match')
            continue
        prob = exact(eq,U,V)
        if init:
            line['exact'] = result(*prob)
        item = line['exact']
        x,gap = assess(item,*prob)
        err = max(err,gap)
        book = U@x[:-1]
        shares = V*x[:-1]
        purchase = x[:-1]/x[:-1].sum()
        close(abs(book).max(),item['value'],PLAN['tol'])
        close(abs(eq@purchase).max(),0.,PLAN['tol'])
        close(abs(book.sum()),0.,PLAN['tol'])
        for level,score in zip(list(limits.values())[1:],scores[1:],strict=True):
            require((item['value']<=level)==(score<=PLAN['tol']),'Independent cap decision')
        if init:
            coeff = np.zeros(len(TYPES))
            coeff[take] = x[:-1]/g[take,0]
            item.update(book=book.tolist(),news=sparse(shares),centered=sparse(purchase),
                        qc=verify(a,book,coeff,y0))
        else:
            quality_check(item['qc'])
            close(abs(book-item['book']).max(),0.,PLAN['tol'])
            for part,k in [(shares,'news'),(purchase,'centered')]:
                diff = [abs(u-item[k].get(str(i),0.)) for i,u in enumerate(part)]
                close(max(diff),0.,PLAN['tol'])
    return ans,err


def sources():
    stock,source = read(qa.OUT),read(fr.OUT)
    check_hashes(stock,qa.FILES)
    check_hashes(source,fr.FILES)
    lo,mid,hi = read(cap.OUT)['ceilings']['next']
    return stock,source,dict(free=None,max=hi,median=mid,min=lo)


def validate(v):
    check_hashes(v,FILES)
    stock,source,limits = sources()
    require(v['limits']==limits and v['plan']==PLAN and list(v['cases'])==list(fr.CASES),'Scope')
    for key,rec in v['cases'].items():
        r,H = np.array(rec['r']),np.array(rec['H'])
        require(r.shape==(len(TYPES),) and H.shape==(3,len(TYPES)) and rec['q']>0.,'Dimensions')
        close(abs(H[:,:3].sum(1)/r[:3].sum()-np.array(source['cases'][key]['portfolio'])/rec['q']).max(),
              0.,PLAN['tol'])
        close(abs(H.sum(0)).max(),0.,PLAN['tol'])
        for w in qa.PERIODS:
            g,t = prepare(w,key,stock,source)
            _,err = window(rec,g,t,limits,ref=rec['windows'][w])
            close(err,rec['worst'][w],1.e-10)
    return v


def run(out):
    private_directory(out)
    stock,source,limits = sources()
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,limits=limits,cases={})
    log = []
    for key,args in fr.CASES.items():
        a = fr.fa.Access(*args)
        z,y = fr.solve(a,fr.derivatives(a),fr.forcing())
        r,H = terms(a,z,y)
        rec = v['cases'][key] = dict(q=float(a.m.c0.q),r=r.tolist(),H=H.tolist(),windows={},worst={})
        for w,dates in qa.PERIODS.items():
            g,t = prepare(w,key,stock,source)
            control = fr.am.moments(np.delete(y[:,:,:13],3,axis=1).transpose(0,2,1),dates)
            close(abs(g-control).max(),0.,1.e-11)
            win,err = window(rec,g,t,limits,a=a,y0=y)
            rec['windows'][w] = win
            rec['worst'][w] = err
            for name,label in universe(GROUP):
                entry = win[name][label]
                log.append(dict(design=key,dates=w,news=name,target=label,
                                need=entry['exact']['value'] if entry['exact'] else None,
                                **{k:e['value'] for k,e in entry['errors'].items()}))
        print(key,max(rec['worst'].values()),flush=True)
    return finish(out,validate(v),{'bounds.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.out is None:
        require(not args.publish,'Need fresh solution')
        validate(read(OUT))
    else:
        result_set = run(args.out)
        if args.publish:
            write_json(OUT,result_set)
