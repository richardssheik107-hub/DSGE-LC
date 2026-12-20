"""Contiguous simulated inventory ratios versus four dated plant panels.

A nonnegative combination of complete windows is considerably more permissive
than a single path. The same coefficients must apply on every date. An
arbitrary part of each window can be counted as free only or all in plant.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import stock_bridge as bridge
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

market = bridge.market
OUT = VERIFY/'lc_evidence_stock_sequences_20261220.json'
FILES = [*bridge.FILES,bridge.OUT,Path(__file__).resolve()]
PLAN = dict(models=bridge.PLAN['cases'],panels=bridge.PLAN['panels'],views=['plant','mix'],
            metrics=['range','step'],tolerance=1.e-7,add=32,maxiter=400,
            note='Any nonnegative mixture of contiguous inventory/output windows, both policies '
                 'pooled. Scale and mixture fixed throughout a panel. Full physical or arbitrary '
                 'fixed fractions of locked goods by window. Nonnegative remainder. '
                 'Conditional forks only at LAST date. Distinct dates use observed output bands.')


def histories(e,name,ref):
    cond,hp = market.cond,market.hp
    idx = cond.forks.PLAN['ids'].index(name)
    meta = cond.ref.validate(read(cond.ref.OUT))['cases'][name]
    require(meta['policy']==ref['policy'],'Frozen fork policy')
    history = cond.read_archive(e/cond.ARCHIVE[idx],meta)
    failures = []
    z,_,_,info = cond.gather(e,history,name,meta,failures)
    known = cond.validate(read(cond.OUT))['results'][name]
    require(not failures and info['complete'] and all(v==known[k] for k,v in info.items()),'Forks')
    keys = ['inv','physical']
    sides = np.stack([z[k]/z['q'] for k in keys],axis=-1)
    times = [history[i,t] for i in range(32) for t in range(69)]
    fresh = np.array([[r[k]/r['q'] for k in keys] for r in times]).reshape(32,69,2)
    seq = cond.forks.core.draw()
    used = sides[np.arange(32)[:,None],np.arange(28)[None,:],seq[:,35:63]]
    require(abs(used-fresh[:,35:63]).max()<1.e-10,'Historical link')
    parts = [fresh]
    folder = e/('消息历史'+name)
    hist = hp.validate(read(hp.OUT))['cases'][name]
    require(hist['policy']==meta['policy'] and hist['complete'] and
            market.digest(folder/'audit.json')==hist['archive'],'Sign reversal archive')
    header = read(folder/'audit.json')
    for i in range(16):
        block,stats = hp.block(header,name,folder,i)
        require(block is not None and stats==hist['records'][i],'History')
        parts.append(np.stack([block[k]/block['q'] for k in keys],axis=-1))
    tapes = bridge.replay.check.design()
    for group,v in ref['groups'].items():
        path = e/('转向'+name)/(group+'.csv')
        require(bridge.replay.check.file_sha(path)==v['digest'] and not v['failed_nodes']
                and not v['stopped'],'Frozen switch archive')
        a = np.full(tapes[group][1].shape+(2,),np.nan)
        with path.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                t,ids = int(row['t']),json.loads(row['paths'])
                require(row['valid']=='True' and np.isnan(a[ids,t]).all() and
                        np.all(tapes[group][1][ids,t]==int(row['sign'])),'Path')
                a[ids,t] = [float(row[k])/float(row['q']) for k in keys]
        require(np.isfinite(a).all() and a.shape[0]*a.shape[1]==v['attempted'],'No gaps')
        parts.append(a)
    require(sum(len(a) for a in parts)==752 and sides.shape==(32,28,16,2),'History sample')
    return parts,sides


def windows(parts,sides,n):
    # All possible starts. Forks are the last action on their matched parent,
    # never 28 counterfactual actions concatenated into a spurious history.
    require(2<=n<=27 and all(len(x.shape)==3 and x.shape[1]>=n and
                              x.shape[2]==2 for x in parts),'Window width')
    blocks = [np.lib.stride_tricks.sliding_window_view(x,n,axis=1).reshape(-1,2,n) for x in parts]
    side = np.empty((32,28,16,2,n))
    for j in range(28):
        t = 35+j
        side[:,j,:,:,:-1] = parts[0][:,None,t-n+1:t,:].transpose(0,1,3,2)
        side[:,j,:,:,-1] = sides[:,j]
    w = np.concatenate([*blocks,side.reshape(-1,2,n)],axis=0)
    require(w.shape==(32*28*16+sum(len(a)*(a.shape[1]-n+1) for a in parts),2,n)
            and np.isfinite(w).all() and np.all(w[:,1]>w[:,0]) and w.min()>0,'Decision bounds')
    return w


def optimize(stock,lo,hi,R,metric):
    """Cut in windows by reduced cost. Certify the last dual against ALL columns."""
    s,l,h = [np.asarray(x,dtype=float) for x in (stock,lo,hi)]
    n = len(s)
    require(metric in PLAN['metrics'] and s.shape==l.shape==h.shape==(n,) and n>1
            and R.ndim==2 and R.shape[1]==n and R.shape[0]>0 and np.isfinite(R).all()
            and R.min()>0 and np.isfinite([s,l,h]).all() and s.min()>0 and l.min()>0
            and np.all(l<=h),'Observations')
    # Auxiliary variables are b_i (remainder), d (its span or step), and,
    # for the span problem, w (a lower bound on b). A k=0 solution b=s
    # yields d<=max(s), so a bounded primal optimum always exists.
    eye = np.eye(n)
    one,zero = np.ones((n,1)),np.zeros((n,1))
    if metric=='range':
        B = np.block([[eye,zero,zero],[-eye,zero,zero],
                      [eye,-one,-one],[-eye,zero,one]])
    else:
        dif = np.diff(eye,axis=0)
        B = np.block([[eye,zero],[-eye,zero],[dif,-one[:-1]],[-dif,-one[:-1]]])
    rhs = np.r_[s,-s,np.zeros(len(B)-2*n)]
    goal = np.eye(B.shape[1])[n]
    max_scale = float(min(s/(l*R.min(0))))
    bound = np.r_[s,np.full(len(goal)-n,max(s))]
    ids = np.unique(np.r_[0,np.argmin(R,axis=0),np.argmax(R,axis=0)])
    for step in range(1,PLAN['maxiter']+1):
        A = np.zeros((len(rhs),len(ids)))
        A[:n] = l[:,None]*R[ids].T
        A[n:2*n] = -h[:,None]*R[ids].T
        opt = linprog(np.r_[goal,np.zeros(len(ids))],A_ub=np.hstack([B,A]),b_ub=rhs,
                      method='highs',options=dict(primal_feasibility_tolerance=1.e-9,
                                                  dual_feasibility_tolerance=1.e-9))
        require(opt.success,opt.message)
        dual = np.minimum(opt.ineqlin.marginals,0.)
        reduced = R@(h*dual[n:2*n]-l*dual[:n])
        close(float(abs(A.T@dual+reduced[ids]).max()),0.,1.e-10)
        lower = float(rhs@dual+bound@np.minimum(goal-B.T@dual,0.)+max_scale*min(0.,float(reduced.min())))
        gap = opt.fun-lower
        if abs(gap)<=PLAN['tolerance']/2:
            break
        pool = np.flatnonzero(reduced<-1.e-10)
        pool = np.setdiff1d(pool,ids)
        require(len(pool)>0,'No new violating column')
        ids = np.r_[ids,pool[np.argsort(reduced[pool])[:PLAN['add']]]]
    else:
        raise ValueError('Column limit')
    b = opt.x[:n]
    k = opt.x[len(goal):]
    y = k@R[ids]
    volume = np.divide(s-b,y,out=l.copy(),where=y>1.e-11)
    volume = np.clip(volume,l,h)
    achieved = np.ptp(b) if metric=='range' else max(abs(np.diff(b)))
    check = max(abs(s-b-volume*y).max(),abs(achieved-opt.fun),max(k.sum()-max_scale,0.),
                -min(opt.x),max(b-s),max(l*y+b-s),max(s-h*y-b))
    require(check<PLAN['tolerance'],'Primal reconstruction')
    used = k>0.
    report = dict(value=float(opt.fun),lower=lower,residual=float(check),iterations=step,
                  used=int(used.sum()),scale=float(k.sum()),columns=len(R),considered=len(ids))
    return report,(b,volume,y,ids[used],k[used])


def validate(v):
    check_hashes(v,FILES)
    bridge.validate(read(bridge.OUT))
    require(v['plan']==PLAN and list(v['panels'])==list(PLAN['panels']),'Design')
    tol = PLAN['tolerance']
    for panel,n in PLAN['panels'].items():
        data = v['panels'][panel]
        # 160 x 69 months plus 41,752 stress dates. Counterfactual
        # endings include the actually selected branch as in the parent audit.
        expected = 2*(160*69+41752-752*(n-1)+32*28*16)
        require(list(data)==PLAN['views'],'Accounting')
        for tag,fits in data.items():
            require(list(fits)==PLAN['metrics'],'Loss')
            for metric,a in fits.items():
                require(a['columns']==expected*(1 if tag=='plant' else 2) and
                        1<=a['iterations']<=PLAN['maxiter'] and
                        0<=a['used']<=a['considered']<=a['columns'] and
                        0<=a['residual']<tol and 0<=a['value'] and
                        abs(a['value']-a['lower'])<tol and 0<=a['scale']<np.inf,'Certificate')
                if tag=='mix':
                    require(a['value']<=data['plant'][metric]['value']+tol,'Enlargement')
            require(fits['step']['value']<=fits['range']['value']+tol and
                    fits['range']['value']<=(n-1)*fits['step']['value']+tol,'Metric nesting')
    return v


def run(base,e,out):
    private_directory(out)
    bridge.validate(read(bridge.OUT))
    ref = bridge.replay.validate(read(bridge.replay.OUT))
    seq = [histories(e,k,ref['cases'][k]) for k in PLAN['models']]
    print('Verified both policy archives',flush=True)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,panels={})
    paths,sets = [],[]
    for label,dates,q,r,s in bridge.surveys.panels(base,e/'库存口径/正式'):
        n = len(s)
        require(n==PLAN['panels'][label] and min(q-r)>0,'Volume')
        w = np.concatenate([windows(*pair,n) for pair in seq],axis=0)
        avg = s.mean()
        results = {}
        for tag in PLAN['views']:
            R = np.ascontiguousarray(w[:,1] if tag=='plant' else w.reshape(-1,n))
            results[tag] = {}
            for loss in PLAN['metrics']:
                result,detail = optimize(s/avg,(q-r)/avg,(q+r)/avg,R,loss)
                b,volume,y,ids,weights = detail
                results[tag][loss] = result
                print(label,tag,loss,result['value'],result['iterations'],flush=True)
                sets.extend(dict(panel=label,view=tag,metric=loss,index=i,weight=k)
                            for i,k in zip(ids,weights,strict=True))
                paths.extend(dict(panel=label,view=tag,metric=loss,month=month,reported=s[t],
                                  output=avg*volume[t],ratio=y[t],remainder=b[t]*avg)
                             for t,month in enumerate(dates))
        v['panels'][label] = results
    return finish(out,validate(v),{'paths.csv':paths,'coefficients.csv':sets})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
