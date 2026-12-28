"""#661. Reconcile eligibility, choices, subsequent dispatch and the fixed market panel."""
import argparse
from pathlib import Path
import numpy as np
# Load the shared empirical factory before descending through the long audit chain.
from . import live_tree as _factory
from . import (dispatch_defer_release as release, dispatch_defer_market as market,
               dispatch_defer_stock as stock, dispatch_defer_compare as compare,
               dispatch_flow_release as levels)
from .record import ROOT, read, require, write_json, fingerprints, private_directory, digest
REG=ROOT/'references/lc_evidence_dispatch_defer_joint_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_defer_joint_20261228.json'
FILES=list(dict.fromkeys([*release.FILES,*market.FILES,*stock.FILES,*compare.FILES,*levels.FILES,
                          levels.PUBLIC,release.PUBLIC,REG,Path(__file__).resolve()]))
signal,solve=release.signal,release.solve
trace=signal.trace
KEYS=compare.KEYS
DATES=release.DAYS
TOL=solve.TOL


def signature():
    return release.hash_object(fingerprints(FILES))


def eligibility(g,u):
    require(g.shape==u.shape and g.ndim==1 and np.isfinite([g,u]).all(),'Same signed roots')
    predicted=g< -TOL
    chosen=u>TOL
    return dict(both=int((chosen&predicted).sum()),only_marginal=int((~chosen&predicted).sum()),
                only_actual=int((chosen&~predicted).sum()),neither=int((~chosen&~predicted).sum()))


def pieces(base,root,rows,archive):
    old,new,changes,prior,interest,amount=[],[],[],[],[],[]
    stream=solve.inputs.generate(base,root,solve.RULE,'B',0,1)
    for i,day in enumerate(DATES):
        block=[]
        for pair in range(8):
            d,k,j,t,(x,v),seal=next(stream)
            folder,head,trial,verdict=rows[day,pair]
            require(day==d and k==pair and seal==head['parent'] and verdict['passed'],'One matched candidate')
            X,V=solve.load(folder,trial['sha'],4-j)
            with solve.model.model.installed(t,'both'):
                require(t.m.title_excluded==0.,'Full plant stock')
                problem=solve.model.Forest(t,x,v,j)
                g=signal.gap.screen(t,x,v,j)['g']
                u=V[0][:,32]*t.m.qref
                a,b,metrics=compare.paths(problem,x,v,j,X,V)
                values=np.column_stack([metrics[s] for s in KEYS])
                block.append((a,b,values,metrics['original_stock_change'],g,u))
        arrays=[np.concatenate(z) for z in zip(*block,strict=True)]
        for destination,value in zip((old,new,changes,prior,interest,amount),arrays,strict=True):
            destination.append(value)
        trace.same(old[-1],archive[i][:,:4])
        trace.same(prior[-1],archive[i][:,4+trace.FIELDS.index('stock')])
    require(next(stream,None) is None,'All eight ordered openings on every date')
    return old,new,changes,prior,interest,amount


def impact(changes):
    require(len(changes)==22 and all(c.shape in ((64,len(KEYS)),(512,len(KEYS))) and np.isfinite(c).all()
            for c in changes),'Complete physical contrasts')
    out={}
    for label,a,b in (('all',0,8),('low',0,4),('high',4,8)):
        month=np.stack([z.reshape(-1,8,len(KEYS))[:,a:b,:].mean((0,1)) for z in changes])
        out[label]=dict(mean=dict(zip(KEYS,month.mean(0).tolist(),strict=True)),
                        positive=dict(zip(KEYS,(month>trace.EPS).sum(0).tolist(),strict=True)),
                        negative=dict(zip(KEYS,(month< -trace.EPS).sum(0).tolist(),strict=True)))
    return out


def assessment(truth,series):
    """Aggregate conditional means, not selected signs; no observed monthly values exported."""
    mu=np.stack([y.mean(0) for y in series])
    def sign(v):
        return int(v>trace.EPS)-int(v< -trace.EPS)
    return dict(pq_sign=sign(np.cov(mu[:,:2].T,ddof=0)[0,1]),
                builds=int((mu[:,2]>trace.EPS).sum()),draws=int((mu[:,2]<-trace.EPS).sum()),
                same_sign_close=(np.logical_and(trace.old.prior.directions(truth)==trace.old.prior.directions(mu),
                                         abs(mu-truth)<=.01).all(1)).sum().item())


def project(base,root):
    stamp=signature()
    ref=read(release.PUBLIC)
    release.verify(ref)
    levels.verify(read(levels.PUBLIC))
    rows=release.review(root)
    require(release.tally(rows)==ref['summary'] and ref['summary']['passed']==176,'No partial series')
    truth,archive=trace.load(root)
    arrays=pieces(base,root,rows,archive['both_'+solve.RULE])
    old,new,change,prior,interest,amount=arrays
    current=[b+v[:,KEYS.index('stock_change')] for b,v in zip(prior,change,strict=True)]
    paired=market.evaluate(base,truth,old,new)
    physical=stock.evaluate(base,old,new,truth,prior,current)
    moved=[(u>TOL).mean() for u in amount]
    body=dict(id=661,source=stamp,impact=impact(change),market=paired,physical=physical,
              eligibility=eligibility(np.concatenate(interest),np.concatenate(amount)),
              probability=round(float(np.mean(moved)),2),dates_any=int(sum(v>0. for v in moved)),
              baseline=assessment(truth,old),revised=assessment(truth,new))
    verify(body)
    # These arrays are private. Retain all paired paths for independent physical bounds.
    directory=root/'joint661'
    path=directory/'panel.npz'
    values={f'{k}_{i}':v for k,seq in zip(('old','new','change','stock','g','u'),arrays,strict=True)
            for i,v in enumerate(seq)}
    if not directory.exists():
        with (private_directory(directory)/'panel.npz').open('xb') as f:
            np.savez_compressed(f,**values)
        write_json(directory/'receipt.json',dict(digest=digest(path),report=body))
    require(read(directory/'receipt.json')==dict(digest=digest(path),report=body),'Frozen paired trajectories')
    with np.load(path,allow_pickle=False) as stored:
        require(set(stored.files)==set(values),'All matched rows')
        for k,v in values.items():
            np.testing.assert_array_equal(stored[k],v)
    return body


def verify(body):
    ref=read(release.PUBLIC)
    release.verify(ref)
    levels.verify(read(levels.PUBLIC))
    require(body['id']==read(REG)['id']==661 and body['source']==signature()
            and ref['summary']['passed']==176,'Full panel of accepted conditional solutions')
    joint=body['eligibility']
    require(sum(joint.values())==1856 and all(type(v) is int and v>=0 for v in joint.values())
            and joint['both']+joint['only_marginal']==read(signal.PUBLIC)['series'][solve.RULE]['profitable']
            and joint['both']+joint['only_actual']==1856-ref['summary']['choice']['lower']
            and 0<=body['probability']<=1. and 0<=body['dates_any']<=22,'Actual and marginal cases')
    for y in (body['baseline'],body['revised']):
        require(y['pq_sign'] in (-1,0,1) and 0<=y['builds']<=22-y['draws']<=22
                and 0<=y['same_sign_close']<=22,'Means and joint proximity')
    a=body['impact']
    for key in KEYS:
        for z in a.values():
            require(0<=z['positive'][key]<=22-z['negative'][key]<=22,'All months')
        trace.same(a['all']['mean'][key],.5*(a['low']['mean'][key]+a['high']['mean'][key]))
    for data in a.values():
        m=data['mean']
        trace.same([m['picked']+m['defer'],m['defer']-m['next_backlog'],m['gate']-m['flex']-m['picked'],
                    m['q']-m['gate']-m['stock'],m['q']-m['own']-m['toll'],
                    m['q']-m['q_sc']-m['q_mica']-m['q_salt'],m['stock']-m['free']-m['reserve'],
                    m['next_picked']-m['defer']-.65625*m['c'],m['held'],m['due']],0.)
    p=body['market']
    require(p['n']==22 and p['band']==.01 and p['columns']==list(market.COLS)
            and p['conditional_means']['full']['paired']==22 and p['conditional_means']['early']['paired']==6,
            'No shortened support')
    for m in market.MODES:
        b=p['branches'][m]
        for w in ('reference','candidate'):
            hits=np.asarray(b[w+'_dates'])
            mass=np.asarray(b[w+'_mass'])
            require(hits.shape==mass.shape==(len(market.COLS),) and (22*mass<=hits+1.e-10).all()
                    and (mass>=0.).all() and (hits<=22).all() and (hits[-1]<=hits).all(),'Original weights')
            other=body['physical']['all']['joint_'+m][w]
            require(hits[-1]==other['support'],'Independent four-way matches')
            trace.same(22*mass[-1],other['mass'])
        trace.same(np.array(b['reference_dates'])+b['gained_dates']-b['lost_dates'],b['candidate_dates'])
    for key,n in (('all',22),('build',11)):
        data=body['physical'][key]
        require(data['n']==n and sum(v['support'] for v in data['stock']['mean_error'].values())==n,
                'All measured stock changes')
    return release.hash_object(body)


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
