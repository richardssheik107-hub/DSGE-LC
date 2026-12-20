"""Finite-sample envelopes of nonlinear monthly returns on existing R7 histories.

A rectangle permits a different state and a different branch for each series
on every date, with optional constant shifts. It is an optimistic outer envelope
of the archived choices only, not a bound on the model outside those histories.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import market_scale as scales, operating_switch_check as audit
from . import conditional_channels as cond, history_components as hp
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_market_band_20261220.json'
FILES = list(dict.fromkeys([*scales.FILES,scales.OUT,*audit.FILES,audit.OUT,
                            *cond.FILES,cond.OUT,*hp.FILES,hp.OUT,Path(__file__).resolve()]))
PLAN = dict(models=['O114','R116'],rules=[0,1],periods=27,ordinary=16*8*68+32*28*16,
            note='Mean and last quote, route volumes with widest rounding bands. '
                 'All dates pooled. All nonlinear decisions retained, including any numerical '
                 'exceedances. Report validity separately; never infer global support.')


def market(levels,prices):
    lo,hi = levels[:2]
    require(len(lo)==28 and (lo<=hi).all() and len(prices)==27,'Dates')
    return np.stack([prices,lo[1:]-hi[:-1]]),np.stack([prices,hi[1:]-lo[:-1]])


def coverage(y,lo,hi):
    require(lo.shape==hi.shape and lo.shape[0]==2 and np.isfinite(y).all()
            and np.all(lo<=hi) and y.shape[0]==2 and y.shape[1]>0,'Support')
    low,high = y.min(1),y.max(1)
    left,right = lo-high[:,None],hi-low[:,None]
    zero = (left<=0)&(right>=0)
    # For closed intervals, an optimum lies on a left endpoint in each dimension.
    counts = [((a[None,:]<=a[:,None])&(a[:,None]<=b[None,:])).astype(int)
              for a,b in zip(left,right,strict=True)]
    joint = int((counts[0]@counts[1].T).max())
    error = np.maximum(left.max(1)-right.min(1),0.)*.5
    zero_gap = np.maximum(np.maximum(left,-right),0.)
    return dict(n=y.shape[1],minimum=low.tolist(),maximum=high.tolist(),
           zero=zero.sum(1).tolist(),zero_joint=int(zero.all(0).sum()),
           shifted=[int(v.sum(1).max()) for v in counts],shifted_joint=joint,
           worst=zero_gap.max(1).tolist(),minimax=error.tolist()),zero_gap


def ordinary(e,name):
    i = cond.forks.PLAN['ids'].index(name)
    expected = cond.ref.validate(read(cond.ref.OUT))['cases'][name]
    history = cond.read_archive(e/cond.ARCHIVE[i],expected)
    errors = []
    x,before,_,meta = cond.gather(e,history,name,expected,errors)
    old = cond.validate(read(cond.OUT))['results'][name]
    require(meta['complete'] and not errors and all(v==old[k] for k,v in meta.items()),'Prior fork')
    fields = ['spot','q']
    parts = [np.stack([np.log(x[k]/before[k]).ravel() for k in fields])]
    folder = e/('消息历史'+name)
    ref = hp.validate(read(hp.OUT))['cases'][name]
    require(digest(folder/'audit.json')==ref['archive'] and ref['complete'] and
            ref['policy']==expected['policy'],'Sign reversals')
    header = read(folder/'audit.json')
    for j in range(16):
        q,info = hp.block(header,name,folder,j)
        require(q is not None and info==ref['records'][j],'Panel')
        parts.append(np.stack([np.diff(np.log(q[k]),axis=1).ravel() for k in fields]))
    data = np.hstack(parts)
    require(data.shape==(2,PLAN['ordinary']),'All observations')
    return data


def stress(e,name,report):
    g = report['cases'][name]['groups']
    folder = e/('转向'+name)
    parts = []
    total,failed,stops = 0,0,0
    for k,v in g.items():
        file = folder/(k+'.csv')
        require(digest(file)==v['digest'],'Frozen archive')
        parents = {}
        unique = 0
        with file.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                unique += 1
                now = np.array([float(row[a]) for a in ['spot','q']])
                require(np.min(now)>0 and np.isfinite(now).all(),'Raw changes undefined')
                t = int(row['t'])
                ids = json.loads(row['paths'])
                for i in ids:
                    if t:
                        u,old = parents[i]
                        require(u+1==t,'State sequence')
                        parts.append(np.log(now/old))
                    else:
                        require(i not in parents,'Duplicate origin')
                    parents[i] = t,now
                total += len(ids)
                failed += len(ids)*(row['valid']!='True')
        require(unique==v['distinct'],'Nodes')
        stops += v['stopped']
    require(total==sum(s['attempted'] for s in g.values()) and
            failed==sum(s['failures'] for s in g.values()),'Ledger')
    return np.array(parts).T,dict(attempted=total,failed=failed,stopped=stops)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['models'])==PLAN['models'],'Design')
    ref = audit.validate(read(audit.OUT))
    for name,model in v['models'].items():
        groups = ref['cases'][name]['groups']
        entry = model['ledger']
        require(entry['failed']==sum(g['failures'] for g in groups.values()) and
                entry['attempted']==sum(g['attempted'] for g in groups.values()) and
                entry['stopped']==sum(g['stopped'] for g in groups.values()),'Parent ledger')
        n = sum(len(t) for b,t in audit.design().values())
        require([r['rule'] for r in model['quotes']]==PLAN['rules'],'Price conventions')
        for r in model['quotes']:
            a,b = r['ordinary'],r['expanded']
            require(a['n']==PLAN['ordinary'] and b['n']==a['n']+entry['attempted']-n,'Coverage')
            for h in (a,b):
                require(0<=h['zero_joint']<=min(h['zero']) and
                        h['zero_joint']<=h['shifted_joint']<=min(h['shifted']),'Intersections')
                for i in (0,1):
                    require(0<=h['zero'][i]<=h['shifted'][i]<=27 and
                            0<=h['minimax'][i]<=h['worst'][i]+1.e-12,'Conditional bands')
            for key in ['zero_joint','shifted_joint']:
                require(a[key]<=b[key],'Enlargement')
            require(all(x+1.e-12>=y for x,y in zip(a['minimax'],b['minimax'],strict=True)),'Overlap')
    return v


def run(base,e,out):
    private_directory(out)
    la = scales.ray.w.la
    src = la.inputs(base,e/'产能口径/正式核验')
    box,_ = la.ledger(src,5,.5)
    quotes = la.price_clocks(base,src)
    verified = audit.validate(read(audit.OUT))
    models,rows = {},[]
    for name in PLAN['models']:
        main = ordinary(e,name)
        extra,ledger = stress(e,name,verified)
        result = []
        for rule in PLAN['rules']:
            entry = dict(rule=rule)
            lo,hi = market(box,quotes[rule][0])
            for label,z in [('ordinary',main),('expanded',np.hstack([main,extra]))]:
                entry[label],gap = coverage(z,lo,hi)
                rows.extend(dict(name=name,rule=rule,scope=label,index=i+37,
                            price=gap[0,i],output=gap[1,i]) for i in range(gap.shape[1]))
            result.append(entry)
        print(name,ledger,result[0]['expanded']['minimax'],flush=True)
        models[name] = dict(ledger=ledger,quotes=result)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,models=models)
    return finish(out,validate(v),{'shortfall.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','e','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
