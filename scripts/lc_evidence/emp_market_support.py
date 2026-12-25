"""Post-hoc common-weight check for reported, lagged and publication-dated stocks."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import emp_market_replay as rp
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_emp_market_support_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = [DOC, rp.OUT, rp.market.OUT, Path(__file__).resolve()]
TOL = PLAN['tolerance']


def comparisons():
    for name,columns in PLAN['comparisons'].items():
        for i in (range(rp.RANKS) if name=='all' else [rp.PRIMARY]):
            for w in range(len(rp.WEIGHTS)):
                yield name,columns,i,w


def grid(folder):
    info = rp.market.validate(read(rp.market.OUT))
    x = {(int(r['rank']),r['quote'],r['omit'],r['stock']):float(r['expost'])
         for file in ('moments.csv','omissions.csv')
         for r in rows(folder/file,info['local_sha256'][file]) if r['block']=='prior'}
    require(len(x)==14*2*23*5, 'Rank, quotation, omission and stock')
    return np.asarray([[[[x[k,q,t,v] for v in rp.VIEWS] for t in ['',*rp.market.src.DATES[:22]]]
                        for q in rp.market.QUOTES] for k in range(1,15)])


def distance(g,x):
    """Distance in sup norm, checked by the dual separating direction."""
    n,d = g.shape
    signs = np.vstack((g.T,-g.T))
    fit = linprog(np.r_[np.zeros(n),1.],A_ub=np.column_stack((signs,-np.ones(2*d))),
                  b_ub=np.r_[x,-x],A_eq=np.r_[np.ones(n),0.][None],b_eq=[1.],
                  method='highs-ds',options={k+'_feasibility_tolerance':PLAN['solver_tolerance']
                                             for k in ('primal','dual')})
    require(fit.success, 'Mixture distance')
    w = fit.x[:n]
    y = fit.ineqlin.marginals
    direction = y[:d]-y[d:]
    gap = ((x-g)@direction).min()
    err = abs(x-w@g).max()
    require(w.min()>=-TOL and abs(w.sum()-1.)<TOL and abs(direction).sum()<=1.+TOL and
            abs(gap-err)<=TOL and abs(err-fit.fun)<=TOL, 'Mixture certificate')
    return float(err)


def score(grid,values,bad):
    inside = ((values>=grid.min((0,1)))&(values<=grid.max((0,1)))).all(-1)
    detail = []
    for policy,idx in zip(*np.nonzero(inside),strict=True):
        x = values[policy,idx]
        both = grid.reshape(-1,len(x))
        dist = distance(both,x)
        near = np.max(np.abs(both-x),axis=1).min()
        exact = [distance(v,x) for v in grid] if dist<=TOL else ['','']
        detail.append(dict(policy=policy,window=idx,failed=bool(bad[policy,idx]),distance=dist,
                           close=exact[0],settle=exact[1],nearest=near))
    hits = [r for r in detail if r['distance']<=TOL]
    result = dict(box=len(detail),pooled=len(hits),close=sum(r['close']<=TOL for r in hits),
                  settle=sum(r['settle']<=TOL for r in hits),
                  single=sum(int(r['nearest']<=TOL) for r in hits),
                  failed=sum(r['failed'] for r in hits))
    return result,detail


def validate(info):
    check_hashes(info,FILES)
    v = rp.validate(read(rp.OUT))
    require(info['plan']==PLAN and TOL==rp.sm.t.mo.EPS and
            info['replay']==v['local_sha256']['replay.npz'] and
            len(info['local_sha256']['distances.csv'])==64, 'Origins')
    for row,(name,cols,i,w) in zip(info['checks'],comparisons(),strict=True):
        a = v['summary'][w]
        require((row['name'],row['rank'],row['weight'])==(name,i+1,rp.WEIGHTS[w]),'Order')
        if name!='dated':
            k = 'ranks_joint' if name=='all' else 'ranks_without_current'
            require(row['box']==a[k][i], 'Box comparison')
        require(0<=row['single']<=min(row['pooled'],row['close']+row['settle'])
                and 0<=min(row['close'],row['settle'])<=max(row['close'],row['settle'])<=
                row['pooled']<=row['box']<=4224 and 0<=row['failed']<=row['pooled'], 'Counts')
    return info


def run(folder,model,out):
    private_directory(out)
    v = rp.validate(read(rp.OUT))
    h = v['local_sha256']['replay.npz']
    require(digest(model/'replay.npz')==h, 'Frozen replay')
    g = grid(folder)
    summary, details = [],[]
    with np.load(model/'replay.npz',allow_pickle=False) as f:
        a,b = f['correlation'],f['failed']
        for name,columns,i,w in comparisons():
            x = a[:,w,:,i,:][:,:,columns]
            label = dict(name=name,rank=i+1,weight=rp.WEIGHTS[w])
            rec,table = score(g[i][:,:,columns],x,b)
            summary.append(dict(**label,**rec))
            details.extend(dict(**label,**r) for r in table)
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),replay=h,checks=summary)
    return validate(finish(out,record,{'distances.csv':details}))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('folder','model','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    rec = run(args.folder,args.model,args.out)
    for row in rec['checks']:
        if row['rank']==10 or row['pooled']:
            print(row)
    if args.publish:
        write_json(OUT,rec)
