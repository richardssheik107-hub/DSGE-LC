"""Smelter survey ratios versus 36 existing local operating laws. No new fit."""
import argparse
from pathlib import Path

import numpy as np

from . import delivery_gap as delivery, operations_grid as grid
from .record import (VERIFY, check_hashes, close, finish, fingerprints, months, private_directory,
                     read, require, rows, write_json)

FILES = [Path(__file__).resolve(), delivery.OUT, grid.OUT]
OUT = VERIFY / 'lc_evidence_stock_shape_20261220.json'
DATES = months('2020-01', '2025-09')
KEYS = months('2023-08', '2025-09')
START = DATES.index(KEYS[0])
SCOPE = dict(start=KEYS[0],end=KEYS[-1],n=len(KEYS),first_index=START,
             location='smelter, last survey on or before month end; no loss correction',
             moments='mean I/Q; sample sd of (I-Iprev)/Qprev; P log and Q simple growth',
             model='first-order ratios, exact expected centered sample covariances; finite path ratios as check',
             mapping='fixed 0 <= b <= 1 of location stock; no claim on title, encumbrance or immediate availability',
             seed=grid.PLAN['seed'],paths=grid.PLAN['paths'],periods=grid.PLAN['periods'])


def links(mean,cov):
    """Columns are price, physical production and inventory flow."""
    require(cov.shape==(3,3) and np.isfinite(cov).all() and mean>=0 and
            np.linalg.eigvalsh(cov).min()>=-1e-12,'Covariance')
    p,q,i=map(float,np.sqrt(cov.diagonal()))
    require(p>0 and q>0 and ((mean==0)==(i==0)),'Only identically zero stock may be degenerate')
    return dict(level=float(mean),flow=i,p=p,q=q,pq=float(cov[0,1]/(p*q)),
                pi=float(cov[0,2]/(p*i)) if i else None,qi=float(cov[1,2]/(q*i)) if i else None)


def survey(folder,checked):
    r=[t for t in rows(folder/'location.csv',checked['local_sha256']['location.csv'])
       if t['nearest']=='False' and float(t['alpha'])==1]
    require([t['month'] for t in r]==KEYS and all(-10<=int(t['days'])<=0 for t in r),'Month end')
    p,q,s,dy,v,w=np.array([[float(t[k]) for k in ('real','book','balance','output','net','ship')]
                             for t in r]).T
    require(min(q.min(),s.min())>0 and dy.min()>-1,'Observed levels')
    prev=q/(1+dy)
    require(np.max(abs(prev[1:]-q[:-1]))<1e-7 and np.max(abs(q-w-v*prev))<1e-7 and
            np.max(abs(np.diff(s)/q[:-1]-v[1:]))<1e-11,'Survey flow identity')
    observed=links(np.mean(s/q),np.cov([p,dy,v]))
    full=next(z for z in checked['studies'] if not z['nearest'] and z['alpha']==1 and z['panel']=='full')
    close(observed['pq'],full['output'])
    close(observed['pi'],full['balance_price'])
    require(observed['flow']>0,'Nondegenerate survey')
    return observed


def load(ir):
    """Unroll y_t=sum_{j<=t} IR[t-j] eps_j, including the initial innovation."""
    n,d,k=ir.shape
    out=np.zeros((n,n,d,k))
    for j in range(n):
        out[j,:j+1]=ir[j::-1]
    return out.reshape(n,n*d,k)


def expected(a,first):
    """Expectation of the within-tape covariance, not the mean of correlations."""
    growth=np.diff(a[first-1:],axis=0)
    require(1<=first<len(a)-1,'Window')
    flat=(growth-growth.mean(axis=0)).reshape(-1,growth.shape[-1])
    return flat.T@flat/(len(growth)-1)


def fixed_share(case,data):
    """Two implied shares; smallest common proportional mismatch, normalized to model moments."""
    l,v=case['level']/data['level'],case['flow']/data['flow']
    if not l and not v:
        return dict(b_level=0.,b_flow=0.,b_star=0.,mismatch=None,shape=None,per_q=None,per_p=None)
    require(min(l,v)>0,'Shape undefined')
    b=min(1.,2*l*v/(l+v))
    return dict(b_level=l,b_flow=v,b_star=b,mismatch=max(abs(b/l-1),abs(b/v-1)),
                shape=v/l,per_q=v/l*data['q']/case['q'],per_p=v/l*data['p']/case['p'])


def read_grid(folder,source):
    ids=source['local_sha256']
    require(not source['failures'] and [t['id'] for t in source['cases']]==list(range(36)),'Complete grid')
    table=rows(folder/'impulses.csv',ids['impulses.csv'])
    n=len(DATES)
    require(grid.PLAN['periods']==n and [tuple(int(t[k]) for k in ('case','month','shock')) for t in table]
            ==[(i,j,k) for i in range(36) for j in range(n) for k in range(4)],'Impulse ordering')
    ir=np.array([[float(t[k]) for k in ('p','q','inventory')] for t in table]).reshape(36,n,4,3)
    paths=rows(folder/'paths.csv',ids['paths.csv'])
    m=grid.PLAN['paths']
    require([(int(t['case']),int(t['path'])) for t in paths]==[(i,j) for i in range(36) for j in range(m)],
            'Path ordering')
    audit=np.array([[float(t[k]) for k in ('r','p','q')] for t in paths]).reshape(36,m,3)
    model=grid.op.Operations(**source['cases'][0]['design'])
    close(model.qref,source['cases'][0]['anchor']['output'],1e-11)
    require(len(model.eps)==16 and np.all(model.prob==1/16) and np.all(model.eps.sum(0)==0)
            and np.array_equal(model.eps.T@model.eps,16*np.eye(4)),'Innovation law')
    tape=np.random.default_rng(grid.PLAN['seed']).integers(16,size=(m,n))
    return ir,audit,model.eps[tape].reshape(m,-1),model.qref


def replay(a,tape,case,reference,data):
    # Recover linear levels, then take ratios without Taylor-expanding their denominators.
    y=(tape@a.transpose(1,0,2).reshape(len(a)*4,-1)).reshape(len(tape),len(a),3)
    p,q,i=y.transpose(2,0,1)
    dp,dq=np.diff(p[:,34:],axis=1),np.diff(q[:,34:],axis=1)
    sp,sq=dp.std(axis=1,ddof=1),dq.std(axis=1,ddof=1)
    cov=((dp-dp.mean(1,keepdims=True))*(dq-dq.mean(1,keepdims=True))).sum(1)/(dp.shape[1]-1)
    old=np.column_stack((cov/(sp*sq),sp,sq))
    err=float(np.max(abs(old-reference)))
    require(err<1e-10,'Common paths')
    inv=case['anchor']['ratio']+i
    close(float(inv.min()*case['anchor']['output']),case['simulation']['stock_min'],1e-10)
    close(float(inv.max()*case['anchor']['output']),case['simulation']['stock_max'],1e-10)
    require((1+q).min()>0 and inv.min()>=0,'Inadmissible linear levels')
    q=q[:,START-1:]+1
    inv=inv[:,START-1:]
    level=(inv[:,1:]/q[:,1:]).mean(1)
    flow=(np.diff(inv,axis=1)/q[:,:-1]).std(axis=1,ddof=1)
    production=(np.diff(q,axis=1)/q[:,:-1]).std(axis=1,ddof=1)
    l,v=level/data['level'],flow/data['flow']
    out=[]
    for j in range(len(tape)):
        shape=float(v[j]/l[j]) if l[j] else None
        out.append(dict(case=case['id'],path=j,b_level=l[j],b_flow=v[j],shape=shape,
                        per_q=(shape*data['q']/production[j] if l[j] else None)))
    return out,err


def validate(v):
    check_hashes(v,FILES)
    require(v['scope']==SCOPE and v['replay_max']<1e-10 and v['replay_max']>=0,'Clock and paths')
    old=grid.validate(read(grid.OUT))
    source=delivery.validate(read(delivery.OUT))
    base=next(t for t in source['studies'] if not t['nearest'] and t['alpha']==1 and t['panel']=='full')
    data=v['observed']
    close(data['pq'],base['output'])
    close(data['pi'],base['balance_price'])
    require(min(data['level'],data['flow'],data['p'],data['q'])>0 and
            all(-1<=data[k]<=1 for k in ('pq','pi','qi')),'Survey moments')
    count=0
    for row,prior in zip(v['cases'],old['cases'],strict=True):
        require(row['id']==prior['id'] and min(row['q'],row['p'])>0 and -1<=row['pq']<=1,'Grid')
        close(row['level'],prior['anchor']['ratio'])
        for k,expected_value in fixed_share(row,data).items():
            if expected_value is None:
                require(row[k] is None,'Degenerate mapping')
            else:
                close(row[k],expected_value,1e-10)
        if row['level']>0:
            require(all(-1<=row[k]<=1 for k in ('pi','qi')) and row['flow']>0,'Stock moments')
            count+=1
        else:
            require(row['flow']==0 and row['pi'] is row['qi'] is None,'Constant stock')
    require(len(v['cases'])==36 and 0<count<36 and v['positive_paths']==count*SCOPE['paths'],'Coverage')
    for k in ('shape','per_q'):
        lo,hi=v['path_extrema'][k]
        require(0<lo<=hi,'Path summaries')
    return v


def run(operations,dispatch,out):
    sig=fingerprints(FILES)
    source=grid.validate(read(grid.OUT))
    data=survey(dispatch,delivery.validate(read(delivery.OUT)))
    ir,ref,tape,qref=read_grid(operations,source)
    cases,paths=[],[]
    err=0.
    for j,case in enumerate(source['cases']):
        ir[j,:,:,2]*=qref/case['anchor']['output']
        a=load(ir[j])
        result=links(case['anchor']['ratio'],expected(a,START))
        cases.append(dict(id=j,**result,**fixed_share(result,data)))
        detail,diff=replay(a,tape,case,ref[j],data)
        err=max(err,diff)
        paths.extend(detail)
    valid=[t for t in paths if t['shape'] is not None]
    limits={k:[min(t[k] for t in valid),max(t[k] for t in valid)] for k in ('shape','per_q')}
    report=dict(sha256_lf=sig,scope=SCOPE,observed=data,cases=cases,replay_max=err,
                positive_paths=len(valid),path_extrema=limits)
    return finish(private_directory(out),validate(report),{'paths.csv':paths})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('operations','dispatch','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    args=vars(cli.parse_args())
    publish=args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Supply both source directories and new destination')
        result=run(**args)
        if publish:
            write_json(OUT,result)
    else:
        require(not publish,'Use local inputs before publishing')
        result=validate(read(OUT))
    pos=[r for r in result['cases'] if r['level']>0]
    print('Cases, positive, common tape discrepancy',len(result['cases']),len(pos),result['replay_max'])
    print(result['observed'],result['path_extrema'])
    for k in ('b_level','b_flow','shape','per_q','per_p','mismatch','pi','qi','pq'):
        print(k,min(t[k] for t in pos),max(t[k] for t in pos))
