"""#674. Which part of model quantity errors is shared with the scheduling proxy?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_intent_release as intent, dispatch_intent_clock as clock
from .record import ROOT, require, fingerprints, read, write_json

REG=ROOT/'references/lc_evidence_dispatch_intent_clock_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_intent_clock_20261228.json'
FILES=list(dict.fromkeys([*intent.FILES,intent.PUBLIC,*clock.FILES,REG,Path(__file__).resolve()]))
advance=intent.advance
ARMS=intent.ARMS
TOL=1.e-10
WINDOWS=dict(all=22,regular=20,prior=3,early=8,joint=6)


def signature():
    return advance.hash_object(fingerprints(FILES))


def sign(x):
    return (x>TOL).astype(int)-(x< -TOL).astype(int)


def component(values):
    """Columns are per-observation additive contributions, inclusive of offsets."""
    require(values.ndim==2 and min(values.shape)>=2 and np.isfinite(values).all(),'Complete component matrix')
    avg=values.mean(axis=0)
    drop=(values.sum(axis=0)-values)/(len(values)-1)
    return dict(mean=avg.tolist(),stable=(sign(drop)==sign(avg)).sum(axis=0).tolist())


def moments(x):
    return (x-x.mean(0,keepdims=True))


def error(pred,actual,model_price,observed_price):
    """Cumulative log growth and all its components use the same dates."""
    n,k=actual.shape
    require(n>=3 and k>=2 and pred.shape==(n,k) and model_price.shape==observed_price.shape==(n,),
            'Aligned output and price changes')
    mp=np.column_stack([pred,pred.sum(1)])
    op=np.column_stack([actual,actual.sum(1)])
    e=mp-op
    mse=np.mean(e**2,0)
    shares=component(e[:,:k]*e[:,[-1]])
    require(abs(sum(shares['mean'])-mse[-1])<=1.e-12,'Exact signed MSE allocation')
    pq=lambda px,q: (moments(px)[:,None]*moments(q)).mean(0).tolist()
    return dict(n=n,hits=(sign(mp)==sign(op)).sum(0).tolist(),
                mae=np.abs(e).mean(0).tolist(),mse=mse.tolist(),contribution=shares,
                market_cov=pq(observed_price,op),model_cov=pq(model_price,mp))


def check(row,n,k):
    require(row['n']==n and len(row['hits'])==k+1 and all(type(i) is int and 0<=i<=n for i in row['hits']),
            'Same dates in every component')
    for key in ('mae','mse','market_cov','model_cov'):
        z=np.asarray(row[key])
        require(z.shape==(k+1,) and np.isfinite(z).all(),'Complete aggregate moments')
        if key in ('mae','mse'):
            require((z>=0).all(),'Nonnegative error statistics')
        else:
            require(abs(z[:-1].sum()-z[-1])<=3.e-9,'Covariance decomposition')
    c=row['contribution']
    require(len(c['mean'])==len(c['stable'])==k and all(type(i) is int and 0<=i<=n for i in c['stable'])
            and abs(sum(c['mean'])-row['mse'][-1])<=3.e-9
            and (np.array(row['mae'])**2<=np.array(row['mse'])+3.e-9).all(),'Signed error decomposition')


def reported(x):
    """Round combined summaries only. No individual months leave the archive."""
    if isinstance(x,dict):
        return {k:reported(v) for k,v in x.items()}
    if isinstance(x,list):
        return [reported(v) for v in x]
    if type(x) is float:
        require(np.isfinite(x),'Finite summaries')
        return round(x,9)
    require(type(x) is int,'Aggregate count')
    return x


def inputs(base,root):
    intent.verify(read(intent.PUBLIC))
    data=intent.load(root)
    truth,_=advance.trace.load(root)
    markets,_=intent.titles.inputs(root)
    monthly={}
    for arm in ARMS:
        months=[]
        for z,y in zip(data[arm],markets[arm],strict=True):
            require(z.shape==(len(y),len(intent.NAMES)) and np.isfinite(z).all(),'Dated signed accounts')
            for i,r in ((0,slice(0,4)),(1,slice(4,8)),(1,slice(8,11))):
                advance.trace.same(z[:,r].sum(1),y[:,i])
            months.append(z.mean(0))
        monthly[arm]=np.stack(months)
    return truth,{a:np.stack([r.mean(0) for r in markets[a]]) for a in ARMS},monthly


def project(base,root):
    stamp=signature()
    truth,market,accounts=inputs(base,root)
    series=clock.observed(base)
    advance.trace.same(truth[:,1],series['steel'])
    flags=dict(all=np.ones(22,bool),regular=~series['expanded'],**{k:series[k] for k in ('prior','early','joint')})
    actual=np.column_stack([series['plan'],truth[:,1]-series['plan']])
    panels={}
    for arm in ARMS:
        plan=accounts[arm][:,4]
        m=market[arm]
        pred=np.column_stack([plan,m[:,1]-plan])
        panels[arm]={}
        for group,b in flags.items():
            row=error(pred[b],actual[b],m[b,0],truth[b,0])
            e=pred[b]-actual[b]
            row['cross']=float(2.*np.mean(e[:,0]*e[:,1]))
            panels[arm][group]=reported(row)
    body=dict(id=674,source=stamp,panels=panels)
    verify(body)
    return body


def verify(body):
    intent.verify(read(intent.PUBLIC))
    require(body['id']==read(REG)['id']==674 and body['source']==signature()
            and set(body['panels'])==set(ARMS),'Sealed schedules')
    for a,d in body['panels'].items():
        require(set(d)==set(WINDOWS),'All time restrictions')
        for g,n in WINDOWS.items():
            row=d[g]
            check(row,n,2)
            mse=row['mse']
            require(abs(mse[2]-mse[1]-mse[0]-row['cross'])<=3.e-9 and
                    row['market_cov']==body['panels']['D'][g]['market_cov'],'Same market and covariance of errors')
            parent=body['panels'][intent.parts.PARENT[a]][g]
            require(all(row[k][0]==parent[k][0] for k in ('hits','mae','mse')),'Inherited plan preserved')
    return advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
