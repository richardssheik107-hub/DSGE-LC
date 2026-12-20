"""Can a constant coverage conversion and a fixed stock reconcile surveys?

The simulated bands permit arbitrary recombination over time. No causal
attribution and no global assertion about unvisited states. All basic
observations, stress paths and changes of survey label remain in scope.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import custody_matching as surveys, switch_transition as replay, market_band as market
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_stock_bridge_20261220.json'
FILES = list(dict.fromkeys([*surveys.FILES,surveys.OUT,*replay.FILES,replay.OUT,
                            *market.FILES,market.OUT,Path(__file__).resolve()]))
PLAN = dict(cases=['O114','R116'],scopes=['free','seller','plant','variable'],
            panels=dict(weekly_last=27,weekly_nearest=27,monthly=17,renamed=8),
            offsets=['same','scaled','signed'],metrics=['range','step'],tolerance=1.e-7,
            note='Normalized by within-panel mean reported stock. Arbitrary level intervals from '
                 'verified nonlinear observations, not global bounds. Same means unit scale, '
                 'nonnegative remainder. Scaled lets coverage be any nonnegative constant. '
                 'Signed also allows a negative remainder. Variable allows arbitrary stock '
                 'classification from free through physical at each date.')
KEYS = ['inv','earmarked','client','physical','q']


def inventory(z):
    inv,held,client,stock,q = (np.asarray(z[k],dtype=float).ravel() for k in KEYS)
    require(inv.size and all(v.shape==inv.shape and np.isfinite(v).all() and min(v)>0
                             for v in (inv,held,client,stock,q)), 'Invalid stocks')
    require(np.max(abs(inv+held+client-stock))<1.e-11 and
            np.max(abs(held-client))<1.e-11,'Ownership and custody')
    return np.array([inv,inv+held,stock])/q


def archive(e,name,ref):
    """Pool levels, including the initial decision on every path."""
    cond,hp = market.cond,market.hp
    idx = cond.forks.PLAN['ids'].index(name)
    meta = cond.ref.validate(read(cond.ref.OUT))['cases'][name]
    require(meta['policy']==ref['policy'],'Incorrect policy')
    data = cond.read_archive(e/cond.ARCHIVE[idx],meta)
    errors = []
    z,_,_,info = cond.gather(e,data,name,meta,errors)
    known = cond.validate(read(cond.OUT))['results'][name]
    require(not errors and info['complete'] and all(v==known[k] for k,v in info.items()),'Forks')
    parts = [inventory(z)]
    folder = e/('消息历史'+name)
    hist = hp.validate(read(hp.OUT))['cases'][name]
    require(hist['policy']==meta['policy'] and hist['complete'] and
            market.digest(folder/'audit.json')==hist['archive'],'History')
    header = read(folder/'audit.json')
    for i in range(16):
        values,stats = hp.block(header,name,folder,i)
        require(values is not None and stats==hist['records'][i],'Reversals')
        parts.append(inventory(values))
    nodes = 0
    count = 0
    for group,v in ref['groups'].items():
        path = e/('转向'+name)/(group+'.csv')
        require(replay.check.file_sha(path)==v['digest'] and not v['failed_nodes']
                and not v['stopped'],'Switch digest')
        vals = {k:[] for k in KEYS}
        visits = 0
        with path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                require(r['valid']=='True','Invalid node')
                visits += len(json.loads(r['paths']))
                for k in KEYS:
                    vals[k].append(float(r[k]))
        a = inventory(vals)
        require(a.shape[1]==v['distinct'] and visits==v['attempted'],'Multiplicities')
        nodes += a.shape[1]
        count += visits
        parts.append(a)
    data = np.hstack(parts)
    ordinary = 32*28*16+16*8*69
    require(data.shape==(3,ordinary+nodes),'Decision months')
    intervals = {key:[float(min(v)),float(max(v))] for key,v in zip(PLAN['scopes'][:3],data,strict=True)}
    intervals['variable'] = [intervals['free'][0],intervals['plant'][1]]
    return dict(policy=ref['policy'],observations=ordinary+count,rows=ordinary+nodes,bands=intervals)


def solve(s,lower,upper,mode,metric,calendar=None):
    """A lower and an upper certificate for the least movement of the remainder.

    If i is high and j is low then s_i-k*h_i - (s_j-k*l_j) <= d_ij * delta.
    Given all these pairwise inequalities, the upper envelope of downward
    cones from the lower endpoints furnishes a feasible remainder series.
    """
    require(mode in PLAN['offsets'] and metric in PLAN['metrics'],'Design')
    n = len(s)
    require(n>1 and s.shape==lower.shape==upper.shape==(n,) and
            np.isfinite([s,lower,upper]).all() and min(s)>0 and min(lower)>0 and
            np.all(upper>=lower),'Observations')
    t = np.arange(n) if calendar is None else np.asarray(calendar)
    require(t.shape==(n,) and np.isfinite(t).all() and min(np.diff(t))>=1,'Calendar')
    dist = np.abs(t[:,None]-t[None,:])
    if metric=='range':
        dist = (dist!=0).astype(float)
    i,j = np.nonzero(dist)
    # Variables k and delta are both nonnegative.
    A = np.column_stack([lower[j]-upper[i],-dist[i,j]])
    b = s[j]-s[i]
    if mode!='signed':
        A = np.vstack([A,np.column_stack([lower,np.zeros(n)])])
        b = np.r_[b,s]
    if mode=='same':
        A = np.vstack([A,[1.,0.],[-1.,0.]])
        b = np.r_[b,1.,-1.]
    goal = np.array([0.,1.])
    opt = linprog(goal,A_ub=A,b_ub=b,method='highs',
                  options=dict(dual_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
    if not opt.success:
        require(mode=='same' and opt.status==2 and max(lower-s)>PLAN['tolerance'],'Infeasible')
        return dict(value=None,excess=float(max(lower-s))),None
    k,delta = opt.x
    dual = opt.ineqlin.marginals
    proof = max(abs(delta-b@dual),max(A.T@dual-goal),max(dual),max(A@opt.x-b),-min(opt.x))
    left,right = s-k*upper,s-k*lower
    if mode!='signed':
        left = np.maximum(0.,left)
    path = np.max(left[:,None]-delta*dist,axis=0)
    observed = np.ptp(path) if metric=='range' else max(abs(np.diff(path))/np.diff(t))
    proof = max(proof,max(path-right),max(left-path),abs(observed-delta))
    require(proof<PLAN['tolerance'],'Dual bound or reconstruction')
    return dict(value=float(delta),scale=float(k),proof=float(proof)),path


def compare(dates,q,r,s,bands,detail,model,panel):
    require(len(dates)==len(q)==len(s)==len(r) and min(q-r)>0 and min(r)>=0,'Panel')
    avg = s.mean()
    x = s/avg
    results = {}
    for name,(lo,hi) in bands.items():
        low,high = (q-r)*lo/avg,(q+r)*hi/avg
        block = dict(under=int(sum(high<x)),over=int(sum(low>x)),
                     largest=float(max(0.,max(1.-high/x))),fits={})
        for mode in PLAN['offsets']:
            block['fits'][mode] = {}
            for metric in PLAN['metrics']:
                record,path = solve(x,low,high,mode,metric)
                if path is not None:
                    detail.extend(dict(model=model,panel=panel,scope=name,mode=mode,
                                  metric=metric,month=dt,reported=s[t],low=low[t]*avg,
                                  high=high[t]*avg,remainder=path[t]*avg,
                                  represented=s[t]-path[t]*avg,scale=record['scale'])
                                  for t,dt in enumerate(dates))
                if name in ('plant','variable') and mode=='signed':
                    check = []
                    for j in range(len(s)):
                        t = np.delete(np.arange(len(s)),j)
                        alt,_ = solve(x[t],low[t],high[t],mode,metric,t)
                        check.append(alt['value'])
                    record['drop'] = float(min(check))
                block['fits'][mode][metric] = record
        results[name] = block
    return results


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['models'])==PLAN['cases'],'Selection')
    checked = replay.validate(read(replay.OUT))
    control = replay.check.validate(read(replay.check.OUT))
    require(checked['matched'],'Replay failed')
    tol = PLAN['tolerance']
    for model,entry in v['models'].items():
        source = checked['cases'][model]
        groups = list(source['groups'].values())
        require(not any(g['failures'] or g['missed'] for g in control['cases'][model]['groups'].values())
                and source['policy']==entry['policy'] and list(entry['panels'])==list(PLAN['panels'])
                and entry['observations']==23168+sum(g['attempted'] for g in groups)
                and entry['rows']==23168+sum(g['distinct'] for g in groups),'Inputs')
        bands = entry['bands']
        require(list(bands)==PLAN['scopes'] and
                bands['variable']==[bands['free'][0],bands['plant'][1]],'Title range')
        for lo,hi in bands.values():
            require(0<lo<=hi and np.isfinite(hi),'Ratio')
        for i in (0,1):
            require(bands['free'][i]<bands['seller'][i]<bands['plant'][i],'Nested stocks')
        for panel,n in PLAN['panels'].items():
            views = entry['panels'][panel]
            require(list(views)==PLAN['scopes'],'Title')
            for name,row in views.items():
                require(0<=row['under'] and 0<=row['over'] and row['over']+row['under']<=n
                        and 0<=row['largest']<1 and bool(row['under'])==(row['largest']>0)
                        and list(row['fits'])==PLAN['offsets'],'Point bound')
                prev = dict(range=np.inf,step=np.inf)
                for mode,r in row['fits'].items():
                    require(list(r)==PLAN['metrics'],'Metrics')
                    for metric,u in r.items():
                        if u['value'] is None:
                            require(mode=='same' and row['over']>0 and u['excess']>tol,'Infeasible')
                            continue
                        require(0<=u['proof']<tol and np.isfinite(u['scale']) and u['scale']>=0
                                and 0<=u['value']<=prev[metric]+tol and np.isfinite(u['value']),'Optimal')
                        if mode=='same':
                            close(u['scale'],1.,tol)
                            require(not row['over'],'Coverage')
                        if name in ('plant','variable') and mode=='signed':
                            require(0<=u['drop']<=u['value']+tol,'Date deletion')
                        if name=='variable':
                            for other in PLAN['scopes'][:-1]:
                                alt = views[other]['fits'][mode][metric]['value']
                                require(alt is None or u['value']<=alt+tol,'Flexible title')
                        prev[metric] = u['value']
                    require(prev['step']<=prev['range']+tol and
                            prev['range']<=(n-1)*prev['step']+tol,'Range versus step')
    return v


def run(base,e,out):
    private_directory(out)
    ref = replay.validate(read(replay.OUT))
    require(ref['matched'],'Transition audit')
    market.validate(read(market.OUT))
    surveys.validate(read(surveys.OUT))
    panels = list(surveys.panels(base,e/'库存口径/正式'))
    require({p:len(d) for p,d,*_ in panels}==PLAN['panels'],'Calendar')
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),models={})
    detail = []
    for model in PLAN['cases']:
        data = archive(e,model,ref['cases'][model])
        print(model,data['bands'],flush=True)
        data['panels'] = {}
        for label,dates,q,r,s in panels:
            values = compare(dates,q,r,s,data['bands'],detail,model,label)
            print(model,label,values['plant']['under'],values['plant']['largest'],
                  values['plant']['fits']['signed']['range']['value'],
                  values['variable']['fits']['signed']['range']['value'],flush=True)
            data['panels'][label] = values
        result['models'][model] = data
    return finish(out,validate(result),{'adjustment.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
