"""Visible counterpart capacity for differences between R7 and surveyed stocks.

Counterpart changes are net observations, never measures of gross shipments.
Each positive/negative weekly movement is usable at most once per LP. Only
nonnegative unexplained stock as in 69. No imputed observations at boundaries.
"""
import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import stock_sequences as ss, weekly_link_inputs as wl
from .record import (VERIFY, check_hashes, close, doc, fingerprints, finish, intake,
                     private_directory, read, require, write_json)

OLD = VERIFY/'lc_evidence_weekly_link_20261220.json'
OUT = VERIFY/'lc_evidence_flow_scope_20261222.json'
FILES = list(dict.fromkeys([*ss.FILES,ss.OUT,*wl.FILES,OLD,Path(__file__).resolve()]))
PLAN = dict(panels=['weekly_last','weekly_nearest'],dates=['2023-07','2025-09'],
            widths=[0,7,14,28,56],views=['mix','plant'],lengths=[27,17],
            costs=['peak','mean'],precision=1.e-7,
            note='SMM survey dates. Fixed coefficients over contiguous windows. Compare to '
                 'the opposite observed movement elsewhere. All calendars use posted interval '
                 'ends and actual elapsed days. Net drawdowns are not actual dispatches. '
                 'Width is a reporting offset, not a fitted physical transit time.')


def design():
    """Keep the complete history, plus a shorter common-date sensitivity."""
    for view in PLAN['views']:
        for n in PLAN['lengths']:
            for cost in PLAN['costs']:
                for mode in ['none','monthly','down','other','pooled','dispatch','both']:
                    yield dict(n=n,view=view,cost=cost,mode=mode,days=0)
                for days in PLAN['widths'][1:]:
                    for mode in ['dispatch','both','either','enlarge']:
                        yield dict(n=n,view=view,cost=cost,mode=mode,days=days)


def observations(base):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    source = wl.seasonal(intake(home,'lc_inventory.csv'),wl.SKEYS)
    c = read(OLD)['summary']['coverage']
    mismatch = [abs(v['total_minus_three']) for v in source.values()]
    require(len(source)==c['n_s'] and min(source).isoformat()==c['inventory_first']
            and max(source).isoformat()==c['inventory_last']
            and sum(x>0 for x in mismatch)==c['s_gap']
            and max(mismatch)==c['s_max_abs_gap'],'Input version')
    return source


def ledger(days,dates,values,mode,delay):
    """Turn external *net* movements into consumable resources and legal dates.

    A positive change outside can absorb a smelter decline. A negative one
    can explain an increase in the smelter category only if returns or
    reclassification are admitted. Eligible dates never generate extra volume.
    """
    require(days==sorted(set(days)) and dates==sorted(set(dates)) and len(dates)>1
            and set(dates)<=set(days) and values.shape==(len(days),2)
            and np.isfinite(values).all() and np.min(values)>=0,'Calendar')
    require(mode in ('none','monthly','down','other','pooled','dispatch','both','either','enlarge')
            and delay>=0 and (mode in ('dispatch','both','either','enlarge') or not delay),
            'Movement rule')
    if mode=='none':
        return []
    if mode=='monthly':
        values = values[[days.index(t) for t in dates]]
        days = dates
    if mode=='pooled':
        values = values.sum(axis=1,keepdims=True)
    loose = mode=='enlarge'
    symmetric = mode in ('either','enlarge')
    slack = timedelta(days=delay)
    clocks = list(zip(dates,dates[1:]))
    moves = []
    for when,gap in zip(days[1:],np.diff(values,axis=0),strict=True):
        for col,change in enumerate(gap):
            if (mode=='down' and col==1) or (mode=='other' and col==0):
                continue
            for direction in (-1,1):
                if mode=='dispatch' and direction==1:
                    continue
                # +/-0.5 tonne independently at either end, in the loose test.
                cap = -direction*change+float(loose)
                if cap<=0:
                    continue
                left = slack if direction==1 or symmetric else timedelta(0)
                right = slack if direction==-1 or symmetric else timedelta(0)
                choices = [i for i,(a,b) in enumerate(clocks) if a-left<when<=b+right]
                if choices:
                    moves.append((when.isoformat(),col,direction,float(cap),choices))
    return moves


def matrices(s,moves,cost,tol,open_rows):
    """All variables except state-window weights. Last rows enforce one use."""
    n = len(s)
    require(n>1 and cost in PLAN['costs'] and 0<=tol<min(s)
            and set(open_rows)<=set(range(n-1)),'Objective')
    width = 1 if cost=='peak' else n-1
    limit = max(s)+tol
    j = n+width
    edges = [(g,i) for g,row in enumerate(moves) for i in row[4]]
    C = np.zeros((len(moves),len(edges)))
    G = np.zeros((n-1,len(edges)))
    cap = np.array([r[3] for r in moves])
    for k,(g,i) in enumerate(edges):
        C[g,k] = 1.
        G[i,k] = moves[g][2]
    A = np.zeros((2*n+2*(n-1)+len(moves),j+len(edges)))
    A[:n,:n] = np.eye(n)
    A[n:2*n,:n] = -np.eye(n)
    D = np.diff(np.eye(n),axis=0)
    H = np.ones((n-1,1)) if width==1 else np.eye(width)
    A[2*n:3*n-1] = np.hstack([D,-H,-G])
    A[3*n-1:4*n-2] = np.hstack([-D,-H,G])
    if len(moves):
        A[4*n-2:,j:] = C
    for i in open_rows:
        # Remove both sign restrictions on this date. No invented transfer.
        A[2*n+i,:] = 0.
        A[3*n-1+i,:] = 0.
    rhs = np.r_[s+tol,-s+tol,np.zeros(2*n-2),cap]
    goal = np.zeros(A.shape[1])
    goal[n:j] = 1./width
    bound = np.r_[s+tol,np.full(width,limit),[cap[g] for g,i in edges]]
    return A,rhs,goal,bound,edges


def optimize(s,q,R,moves,cost,tol=0.,open_rows=()):
    """Dantzig pricing over every frozen column and a finite residual bound."""
    n = len(s)
    require(s.shape==q.shape==(n,) and q.min()>0 and R.ndim==2 and R.shape[1]==n
            and R.min()>0 and np.isfinite([s,q]).all() and np.isfinite(R).all(),'Panel')
    A,b,goal,bound,edges = matrices(s,moves,cost,tol,open_rows)
    top = float(min((s+tol)/(q*R.min(0))))
    ids = np.unique(np.r_[np.argmin(R,axis=0),np.argmax(R,axis=0)])
    for it in range(1,401):
        H = np.zeros((len(b),len(ids)))
        H[:n] = R[ids].T*q[:,None]
        H[n:2*n] = -H[:n]
        res = linprog(np.r_[goal,np.zeros(len(ids))],A_ub=np.hstack([A,H]),b_ub=b,
                      method='highs-ds',options=dict(dual_feasibility_tolerance=1.e-9,
                                                     primal_feasibility_tolerance=1.e-9))
        require(res.success,res.message)
        dual = np.minimum(res.ineqlin.marginals,0.)
        price = R@(q*(dual[n:2*n]-dual[:n]))
        close(abs(price[ids]+H.T@dual).max(),0.,1.e-10)
        lb = float(b@dual+np.minimum(goal-A.T@dual,0.)@bound+min(price.min(),0.)*top)
        if abs(res.fun-lb)<.25*PLAN['precision']:
            break
        pool = np.setdiff1d(np.flatnonzero(price<-1.e-10),ids)
        require(len(pool)>0,'Missing column')
        ids = np.r_[ids,pool[np.argsort(price[pool])[:32]]]
    else:
        raise ValueError('Column iterations')
    level = res.x[:n]
    k = res.x[len(goal):]
    model = q*(k@R[ids])
    transfers = np.zeros(n-1)
    assigned = np.zeros(len(moves))
    allocation = []
    for a,(g,i) in zip(res.x[len(goal)-len(edges):len(goal)],edges,strict=True):
        t,col,direction,cap,available = moves[g]
        require(i in available and direction in (-1,1),'Edge sign')
        assigned[g] += a
        transfers[i] += a*direction
        if a>0:
            allocation.append((t,col,direction,i,a))
    loose = np.diff(level)-transfers
    valid = np.array([i not in open_rows for i in range(n-1)])
    effective = np.where(valid,abs(loose),0.)
    criterion = effective.max() if cost=='peak' else effective.mean()
    check = float(max(abs(model+level-s).max()-tol,-min(res.x),abs(criterion-res.fun),
                      k.sum()-top,max((a-r[3] for a,r in zip(assigned,moves,strict=True)),default=0.),
                      max(A@res.x[:len(goal)]+H@k-b),0.))
    require(check<PLAN['precision'],'Reconstructed balance')
    used = k>0
    out = dict(value=float(res.fun),lower=lb,residual=check,iterations=it,columns=len(R),
               inspected=len(ids),used=int(used.sum()),open=len(open_rows))
    return out,(level,model,transfers,loose,valid,allocation,ids[used],k[used])


def prepare(base,e):
    stock = observations(base)
    keys = list(stock)
    values = np.array([[v['downstream_t'],v['other_t']] for v in stock.values()])
    panels = {}
    for name,dates,q,err,s in ss.bridge.surveys.panels(base,e/'库存口径/正式'):
        if name not in PLAN['panels']:
            continue
        require(min(q)>0 and np.all(err==0) and len(s)==len(dates)==27,'SMM output')
        smm = ss.bridge.surveys.rm.sp
        _,endpoints = smm.stock(base,dates,name=='weekly_nearest',.99)
        chosen = [wl.date.fromisoformat(t) for t in endpoints]
        matched = smm.mix.dg.calendar(dates,stock={d.isoformat():v for d,v in stock.items()},
                                     near=name=='weekly_nearest')
        require([d for d,_ in matched]==endpoints and
                [stock[t]['smelter_t'] for t in chosen]==s.tolist(),'Endpoint reconstruction')
        panels[name] = (dates,chosen,q,s)
    require(list(panels)==PLAN['panels'],'Calendar')
    return keys,values,panels


def evaluate(spec,panel,days,values,w):
    n = spec['n']
    mode = spec['mode']
    width = spec['days']
    _,dates,q,s = [a[-n:] for a in panel]
    avg = float(s.mean())
    moves = ledger(days,dates,values,mode,width)
    units = [(t,col,sign,v/avg,allowed) for t,col,sign,v,allowed in moves]
    R = w.reshape(-1,n) if spec['view']=='mix' else np.ascontiguousarray(w[:,1])
    relaxed = []
    if mode=='enlarge':
        relaxed = [i for i,(a,b) in enumerate(zip(dates,dates[1:]))
                   if (a-days[0]).days<width or (days[-1]-b).days<width]
    r,d = optimize(s/avg,q/avg,R,units,spec['cost'],.5/avg if mode=='enlarge' else 0.,relaxed)
    return r,d


def validate(v):
    check_hashes(v,FILES)
    old = ss.validate(read(ss.OUT))
    require(v['plan']==PLAN and list(v['results'])==PLAN['panels'],'Design')
    eps = PLAN['precision']
    for panel,records in v['results'].items():
        known = {}
        for spec,row in zip(design(),records,strict=True):
            require(spec==row['case'],'Ordering')
            label,n,mode,cost,width = (spec[k] for k in ['view','n','mode','cost','days'])
            number = 2*(160*69+41752-752*(n-1)+32*28*16)*(2 if label=='mix' else 1)
            require(row['columns']==number and 0<=row['used']<=row['inspected']<=number
                    and 1<=row['iterations']<=400 and 0<=row['open']<n-1 and
                    (mode=='enlarge' or row['open']==0),'Counts')
            value = row['value']
            require(np.isfinite(value) and value>=0 and abs(value-row['lower'])<eps
                    and 0<=row['residual']<eps,'Numerical bounds')
            if n==27 and mode=='none' and cost=='peak':
                close(value,old['panels'][panel][label]['step']['value'],eps)
            if width:
                last = PLAN['widths'][PLAN['widths'].index(width)-1]
                earlier = mode if last or mode=='dispatch' else 'both'
                require(value<=known[label,n,cost,earlier,last]+eps,'Wider observation period')
            for alt in {'both':['dispatch'],'either':['both'],'enlarge':['either']}.get(mode,[]):
                require(value<=known[label,n,cost,alt,width]+eps,'Movement direction')
            if mode=='both' and not width:
                for alt in ['pooled','monthly','down','other']:
                    require(value<=known[label,n,cost,alt,0]+eps,'Pool restrictions')
            if mode!='none':
                require(value<=known[label,n,cost,'none',0]+eps,'No movements')
            if cost=='mean':
                peak = known[label,n,'peak',mode,width]
                require(value<=peak+eps and peak<=(n-1)*value+eps,'Aggregation')
            if label=='plant':
                require(value+eps>=known['mix',n,cost,mode,width],'Stock definition')
            known[label,n,cost,mode,width] = value
    return v


def calculate(base,e,out,windows_by_size):
    source = fingerprints(FILES)
    keys,values,panels = prepare(base,e)
    paths,flows,weights = [],[],[]
    result = dict(plan=PLAN,sha256_lf=source,results={})
    for label,panel in panels.items():
        records = []
        for i,spec in enumerate(design()):
            n = spec['n']
            stats,d = evaluate(spec,panel,keys,values,windows_by_size[n])
            b,y,m,u,active,assign,ids,coef = d
            records.append(dict(case=spec,**stats))
            when,calendar,q,s = [z[-n:] for z in panel]
            avg = s.mean()
            for j,t in enumerate(when):
                paths.append(dict(panel=label,id=i,month=t,stamp=calendar[j].isoformat(),
                                  q=q[j],reported=s[j],matched=y[j]*avg,remainder=b[j]*avg,
                                  transfer=m[j-1]*avg if j else None,
                                  unpaired=u[j-1]*avg if j else None,
                                  constrained=bool(j and active[j-1])))
            for t,col,sign,h,x in assign:
                flows.append(dict(panel=label,id=i,stamp=t,external=col,into_smelter=sign,
                                  month=when[h+1],allocated=avg*x))
            for idx,a in zip(ids,coef,strict=True):
                weights.append(dict(panel=label,id=i,column=idx,value=a))
        print(label,len(records),flush=True)
        result['results'][label] = records
    return finish(out,validate(result),{'paths.csv':paths,'flows.csv':flows,'weights.csv':weights})


def run(base,e,out):
    private_directory(out)
    ss.validate(read(ss.OUT))
    audit = ss.bridge.replay.validate(read(ss.bridge.replay.OUT))
    require(audit['matched'],'Original replay')
    seq = [ss.histories(e,k,audit['cases'][k]) for k in ss.PLAN['models']]
    data = {n:np.concatenate([ss.windows(*pair,n) for pair in seq],axis=0)
            for n in PLAN['lengths']}
    return calculate(base,e,out,data)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
