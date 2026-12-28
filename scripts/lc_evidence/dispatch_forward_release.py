"""#685. Reconcile production plans, order cohorts and shipping commitments."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_attribution_release as prior, dispatch_forward_bulletin as bulletin,
               dispatch_forward_orders as orders)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_forward_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_forward_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*bulletin.FILES,*orders.FILES,REG,Path(__file__).resolve()]))
intent=prior.test.intent
titles=intent.titles
advance=titles.advance
same=titles.same
CONTRASTS=(('A','A0'),('A','D'),('A0','D'),('S','D'))
GROUPS=('all','ordered_regular','early')
TERMS=('execution','revision','next_vs_output')
FIELDS=orders.FIELDS[1:]
SIGN=1.e-10


def signature():
    return advance.hash_object(fingerprints(FILES))


def plans(d):
    y=np.column_stack([np.log(d[k]) for k in ('q','current_plan','next_plan')])
    q,h,f=y.T
    return np.column_stack([q-h,f-h,f-q])


def compare(x):
    require(len(x)>=2 and np.isfinite(x).all(),'Dated execution and following plans')
    e,r,g=x.T
    same(r,e+g)
    v=(x-x.mean(0)).T@(x-x.mean(0))/len(x)
    same(v[0,1],v[0,0]+v[0,2])
    same(v[1,1],v[0,0]+2*v[0,2]+v[2,2])
    return dict(n=len(x),sd=np.sqrt(np.diag(v)).tolist(),mean=x.mean(0).tolist(),
                cov=v[0,1:].tolist(),positive=(x>SIGN).sum(0).tolist(),
                opposite=int((((e>SIGN)&(g< -SIGN))|((e< -SIGN)&(g>SIGN))).sum()))


def observed(base,truth):
    x,z=[bulletin.load(base.parent,k,titles.DAYS) for k in ('A','B')]
    for k in x:
        np.testing.assert_array_equal(x[k],z[k])
    same(np.log(x['q']/x['prev_q']),truth[:,1])
    same(np.log(x['current_plan']/x['prev_q']),prior.test.clock.observed(base)['plan'])
    h=plans(x)
    days=np.log(x['next_days']/x['days'])
    daily=h-np.column_stack([np.zeros(len(h)),days,days])
    masks=dict(all=np.ones(len(h),bool),ordered_regular=x['safe']&x['regular'],early=x['early'])
    return masks,dict(monthly=h,daily=daily)


def gather(base,root):
    sealed=intent.load(root)
    a=advance.complete(advance.release,root)
    b=advance.complete(titles.revoke.release,root)
    s=titles.joint.release.review(root)
    it=advance.release.stream(base,root,a)
    track={arm:[] for arm in titles.ARMS}
    differences={f'{h}_{l}':[] for h,l in CONTRASTS}
    for i,day in enumerate(titles.DAYS):
        rows=[]
        for k in range(8):
            date,pair,j,t,x,v,prob,tree=next(it)
            require((date,pair)==(day,k),'Chronological pairing')
            path,_,tag,_=s[day,k]
            dest,_,seal,_=b[day,k]
            surprise=titles.joint.solve.load(path,tag['sha'],4-j)
            revoke=titles.revoke.release.solve.load(dest,seal['sha'],j)
            rows.append(orders.extract(t,x,v,j,prob,*tree,*surprise,*revoke))
        data={arm:{key:np.concatenate([r[arm][key] for r in rows])
                   for key in orders.FIELDS} for arm in titles.ARMS}
        for arm,d in data.items():
            y=plans(d)
            old=sealed[arm][i]
            same(y[:,0],old[:,5:8].sum(1))
            same(np.log(d['current_plan']/d['prev_q']),old[:,4])
            track[arm].append(y.mean(0))
        for h,l in CONTRASTS:
            delta=np.column_stack([(data[h][key]-data[l][key])/data['D']['prev_q'] for key in FIELDS])
            differences[h+'_'+l].append(delta.mean(0))
    require(next(it,None) is None,'Through last signed address')
    return {k:np.stack(v) for k,v in track.items()},{k:np.stack(v) for k,v in differences.items()}


def project(base,root):
    stamp=signature()
    prior.verify(read(prior.PUBLIC))
    truth,_=advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    masks,actual=observed(base,truth)
    archive,changes=gather(base,root)
    same(changes['A_D'],changes['A_A0']+changes['A0_D'])
    result={}
    for key,mask in masks.items():
        panel={k:compare(y[mask]) for k,y in (actual|archive).items()}
        for k,y in archive.items():
            err=y[mask]-actual['monthly'][mask]
            panel[k]['rmse']=np.sqrt(np.mean(err**2,axis=0)).tolist()
            panel[k]['hits']=[int(((u>SIGN)&(v>SIGN)|(u< -SIGN)&(v< -SIGN)|
                                   (abs(u)<=SIGN)&(abs(v)<=SIGN)).sum())
                              for u,v in zip(y[mask].T,actual['monthly'][mask].T,strict=True)]
        result[key]=panel
    contrasts={k:dict(zip(FIELDS,v.mean(0).tolist(),strict=True)) for k,v in changes.items()}
    body=dict(id=685,source=stamp,panels=result,contrasts=contrasts)
    verify(body)
    return body


def verify(body):
    prior.verify(read(prior.PUBLIC))
    require(body['id']==read(REG)['id']==685 and body['source']==signature() and
            set(body['panels'])==set(GROUPS) and set(body['contrasts'])=={h+'_'+l for h,l in CONTRASTS},
            'Plan, dispatch and advance comparison')
    for name,panel in body['panels'].items():
        require(set(panel)=={*titles.ARMS,'monthly','daily'},'Both ledgers and four signed arms')
        n=panel['monthly']['n']
        require((name=='all' and n==22) or (name=='early' and n==3) or
                (name=='ordered_regular' and 2<=n<=8),'Release and expansion masks')
        for arm,row in panel.items():
            require(row['n']==n and 0<=row['opposite']<=n and len(row['sd'])==len(row['mean'])==3
                    and len(row['cov'])==2 and len(row['positive'])==3 and
                    all(0<=x<=n for x in row['positive']) and all(s>=0. for s in row['sd']),
                    'Calendar and execution counts')
            a,b,c=row['mean']
            s,t,u=row['sd']
            q,r=row['cov']
            same(a+c,b)
            same(q,r+s*s)
            same(t*t,s*s+u*u+2*r)
            if arm in titles.ARMS:
                require(len(row['hits'])==len(row['rmse'])==3 and all(0<=x<=n for x in row['hits'])
                        and all(r>=0 and np.isfinite(r) for r in row['rmse']),'Conditional-mean errors')
    data=body['contrasts']
    for h in data.values():
        require(set(h)==set(FIELDS) and np.isfinite(list(h.values())).all(),'Complete plan contrasts')
        same(h['q'],h['now_batch']+h['now_unassigned'])
        same(h['next_plan'],h['known_batch']+h['later_batch']+h['next_unassigned'])
    for k in FIELDS:
        same(data['A_D'][k],data['A0_D'][k]+data['A_A0'][k])
    for k in ('A_A0','S_D'):
        for j in ('prev_c','current_plan'):
            same(data[k][j],0.)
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
