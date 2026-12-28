"""#695. Where do the two signals cease to move as in the observations?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_signal_inputs as inputs, dispatch_signal_box as box,
               dispatch_attribution_release as history)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_signal_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_signal_20261228.json'
FILES=list(dict.fromkeys([*history.FILES,history.PUBLIC,*inputs.FILES,*box.FILES,REG,Path(__file__).resolve()]))
m=history.test
intent=m.intent
STAGES=('observed','origin','plan','basis','both','lag','dispatch')
CHANGES=('use_plan','use_basis','nonlinear','dispatch')
GROUPS={'all':22,'regular':20,'joint':6}


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-11)


def signature():
    return m.advance.hash_object(fingerprints(FILES))


def coordinates(terms,dates):
    require(len(terms)==len(dates) and set(terms)==set(dates),'Fixed opening addresses')
    centers=[]
    projections=[]
    for d in dates:
        row=terms[d]
        z=np.array(row['unchanged'])
        gap=np.array(row['request'])-z
        a=np.asarray(row['slope'])*np.asarray(row['radii'])
        r=row['response']
        same(gap,row['gap'])
        same(a,r['unit_jacobian'])
        single=[box.choose(a[j],gap[j]) for j in range(2)]
        u=np.array(r['nearest']['unit_control'])
        same(a@u,r['nearest']['achieved'])
        same(u*row['radii'],r['nearest']['control'])
        require(max(abs(u))<=1.,'One-lag limits')
        delta=np.stack([a@v for v in (*single,u)])
        best=np.clip(gap,-abs(a).sum(1),abs(a).sum(1))
        same(np.diag(delta[:2]),best)
        require(np.all(np.linalg.norm(delta-gap,axis=1)+1.e-11>=np.linalg.norm(delta[-1]-gap)),
                'The joint image must be at least as close as either partial fit')
        centers.append(z)
        projections.append(delta)
    origin=np.stack(centers)
    plan,basis,both=np.stack(projections).transpose(1,0,2)
    return dict(origin=origin,plan=origin+plan,basis=origin+basis,both=origin+both)


def cov(y):
    v=y-y.mean(0)
    return float(np.mean(v[:,0]*v[:,1]))


def describe(data):
    observed=data['observed']
    require(set(data)==set(STAGES) and all(y.shape==observed.shape and np.isfinite(y).all()
            for y in data.values()),'Joint date support')
    values={k:dict(cov=cov(y),sd=y.std(0).tolist(),rmse=np.sqrt(((y-observed)**2).mean(0)).tolist())
            for k,y in data.items()}
    g,b,j,h,d=(data[key] for key in ('plan','basis','both','lag','dispatch'))
    initial=data['origin']
    plan=.5*((g-initial)+(j-b))
    price=.5*((b-initial)+(j-g))
    same(plan+price,j-initial)
    # Contributions to changes in the fitted moments projected on the two
    # observed signals. These add to a difference, not an R-squared.
    u=observed-observed.mean(0)
    variances=(u*u).sum(0)
    require((variances>0.).all(),'Non-degenerate signals')
    def account(y):
        return ((u*y).sum(0)/variances).tolist()
    components=dict(zip(CHANGES,[account(y) for y in (plan,price,h-j,d-h)],strict=True))
    same(np.array(list(components.values())).sum(0),account(d-initial))
    v={k:r['cov'] for k,r in values.items()}
    ledger=dict(use_plan=.5*(v['plan']-v['origin']+v['both']-v['basis']),
                use_basis=.5*(v['basis']-v['origin']+v['both']-v['plan']),
                nonlinear=v['lag']-v['both'],dispatch=v['dispatch']-v['lag'])
    return dict(n=len(observed),moments=values,changes=ledger,signal_loading=components,
                total_loading=account(d-initial))


def project(base,root):
    stamp=signature()
    history.verify(read(history.PUBLIC))
    truth,_=m.advance.trace.load(root)
    clock=m.clock.observed(base)
    prior,_=history.series(base,truth,clock)
    days=m.advance.DAYS
    (terms,lag),(other,replay)=[inputs.load(base,root,e) for e in 'AB']
    require(terms==other,'Both tangent copies')
    np.testing.assert_array_equal(lag,replay)
    actual=np.column_stack([clock['plan'],prior])
    same(actual,[terms[d]['request'] for d in days])
    own=intent.load(root)['D']
    require(intent.NAMES[0]=='p_basis' and intent.NAMES[4]=='q_plan' and
            len(own)==len(days)==22,'Same contractual clock')
    dispatch=np.stack([z[:,[4,0]].mean(0) for z in own])
    data=dict(observed=actual,**coordinates(terms,days),lag=lag,dispatch=dispatch)
    selection=dict(all=np.ones(22,bool),regular=~clock['expanded'],joint=clock['joint'])
    panels={key:describe({name:v[mask] for name,v in data.items()}) for key,mask in selection.items()}
    result=dict(id=695,source=stamp,panels=panels)
    verify(result)
    return result


def verify(body):
    history.verify(read(history.PUBLIC))
    require(body['id']==read(REG)['id']==695 and body['source']==signature() and
            read(REG)['windows']==GROUPS and set(body['panels'])==set(GROUPS),'Registered panels')
    for k,v in body['panels'].items():
        y=v['moments']
        require(v['n']==GROUPS[k] and set(y)==set(STAGES) and
                set(v['changes'])==set(v['signal_loading'])==set(CHANGES),'Opening decomposition')
        for z in y.values():
            require(len(z['sd'])==len(z['rmse'])==2 and min(*z['rmse'],*z['sd'])>=0. and
                    abs(z['cov'])<=np.prod(z['sd'])+1.e-12,'Finite pair moments')
        same(y['observed']['rmse'],[0.,0.])
        for j,key in enumerate(('plan','basis')):
            require(y[key]['rmse'][j]<=y['both']['rmse'][j]+1.e-11,'One-axis lower bound')
        norm=lambda s: float(np.linalg.norm(y[s]['rmse']))
        require(norm('both')<=min(norm(s) for s in ('origin','plan','basis'))+1.e-11,
                'Minimum joint distance')
        same(sum(v['changes'].values()),y['dispatch']['cov']-y['origin']['cov'])
        same(np.array(list(v['signal_loading'].values())).sum(0),v['total_loading'])
    return m.advance.hash_object(body)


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
