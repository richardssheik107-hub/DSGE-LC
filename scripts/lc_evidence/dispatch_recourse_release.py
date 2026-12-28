"""#701. How much interruption can be absorbed without changing any shipment?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_defer_inputs as prior, dispatch_recourse_cells as cells,
               dispatch_recourse_bounds as bounds, dispatch_intent_release as signed)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_recourse_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_recourse_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,*signed.FILES,signed.PUBLIC,*cells.FILES,*bounds.FILES,REG,
                         Path(__file__).resolve()]))
ARMS=('unchanged','dedicated_low','dedicated_high','shared_low','shared_high','fresh_only')
ROUTES=('sc','mica')
GROUPS=dict(all=22,q1=6,rest=16)
FIELDS=('first','two','through_terminal','protected','end_positive','required_feed','room')
TOL=1.e-10


def signature():
    return signed.advance.hash_object(fingerprints(FILES))


def limits(t,x,z):
    data=cells.cells(t,x,z)
    m=t.m
    fresh=(1.-m.e)*x[:,19]
    # Keep old advance title. Only newly processed current contracts can
    # switch, subject also to the residual own spot-delivery margin.
    spare=(1.-m.share)*(z['ds']+fresh)-m.tau*fresh
    require(min(spare.min(),fresh.min())>0.,'Original fresh residual')
    fresh_cap=np.minimum((1.-m.tau)*fresh,spare)
    upper=data['upper']
    low=data['lower']
    require((upper>=low-TOL).all(),'Contract overlap bounds')
    access=dict(unchanged=0.*upper,dedicated_low=np.minimum(data['room'],low),
                dedicated_high=np.minimum(data['room'],upper),shared_low=low,shared_high=upper,
                fresh_only=np.minimum(upper,fresh_cap[:,None]))
    return data,access


def per_pair(opening,arrivals,use,room,stock,end_min):
    # Every row describes one target and one subsequent branch. Later own
    # purchases/use stay at original values through the terminal layer.
    e=bounds.envelope(opening,arrivals,use,room)
    np.testing.assert_allclose(stock,opening[:,None]+np.cumsum(arrivals-use,axis=1),rtol=0.,atol=TOL)
    require((end_min<=stock[:,1]+TOL).all() and min(end_min)>0.,'Physical later inventories')
    cap=(room.sum(1)+end_min)/arrivals.sum(1)
    final=np.minimum(e['both'],cap)
    require((final>=0.).all() and (final<=e['both']+TOL).all(),'Later stocks cannot expand support')
    groups=final.reshape(-1,8)
    # Taking the maximum available first-period conversion weakly increases
    # all successors' stocks. The minimum across branches is therefore valid.
    common=np.repeat(groups.min(1),8)
    safe=(stock[:,0]+room[:,0]>arrivals[:,0])&(end_min+room.sum(1)>arrivals.sum(1))
    require(not np.any(safe&(final<1.-TOL)),'Endpoint sign agrees with cutoff')
    # This fifth statistic uses a strict inequality, not f_max == 1.
    return np.column_stack([e['first'],e['both'],final,common,safe.astype(float),
                            e['need_both']/use.sum(1),room.sum(1)/use.sum(1)])


def tree(t,x,v,j):
    require(j in (1,2) and len(x)==len(v)==5,'Two dates strictly before terminal')
    blocks=[]
    last=[]
    for i in range(j,5):
        z=t.allocation(x[i],v[i])
        if i<=j+1:
            a,b=limits(t,x[i],z)
            blocks.append((a,b))
        else:
            a=dict(closing=(1.+z['raw_end'])*t.m.feed0,opening=(1.+x[i][:,25:27])*t.m.feed0)
            own=np.column_stack([z['q_'+r]-z['toll_'+r] for r in ROUTES])
            np.testing.assert_allclose(a['closing'],a['opening']+z['raw_buy']*t.m.feed0-own,rtol=0.,atol=TOL)
        if i>j:
            np.testing.assert_allclose(np.repeat(old,8,axis=0),a['opening'],rtol=0.,atol=TOL)
            last.append(a['closing'].reshape(8**(j+1),-1,2).min(1))
        old=a['closing']
    floors=np.minimum.reduce(last)
    (a,p),(b,q)=blocks
    rows={}
    for i,route in enumerate(ROUTES):
        def pair(y,w,key):
            return np.column_stack([np.repeat(y[key][:,i],8),w[key][:,i]])
        receipts,use,balances=[pair(a,b,k) for k in ('arrivals','use','closing')]
        initial=np.repeat(a['opening'][:,i],8)
        for k in ARMS:
            rows[route,k]=per_pair(initial,receipts,use,pair(p,q,k),balances,floors[:,i])
    return rows


def project(base,root):
    stamp=signature()
    signed.verify(read(signed.PUBLIC))
    seq=prior.generate(base,root,'i1_near','B',0,1)
    dates=signed.titles.DAYS
    results=[]
    for day in dates:
        sample=[]
        for k in range(8):
            date,index,j,t,(x,v),h=next(seq)
            require((date,index)==(day,k) and h['arm']=='both','Original D opening')
            with prior.market.model.installed(t,'both'):
                sample.append(tree(t,x,v,j))
        result={key:np.concatenate([s[key] for s in sample]) for key in sample[0]}
        require(all(y.shape==(8**(j+2),len(FIELDS)) for y in result.values()),'All target histories')
        results.append(result)
    require(next(seq,None) is None,'Complete date cohort')
    q1=np.array([int(day[5:])<=3 for day in dates])
    panels={}
    for k,mask in dict(all=np.ones(22,bool),q1=q1,rest=~q1).items():
        panels[k]={}
        for route in ROUTES:
            panel={}
            for arm in ARMS:
                selected=[results[i][route,arm] for i in np.flatnonzero(mask)]
                mean=np.mean([s.mean(0) for s in selected],axis=0)
                panel[arm]=dict(zip(FIELDS,mean.tolist(),strict=True),
                                minimum=float(min(x[:,3].min() for x in selected)))
            panels[k][route]=panel
    body=dict(id=701,source=stamp,targets=sum(len(z['sc','unchanged'])//8 for z in results),
              panels=panels)
    verify(body)
    return body


def verify(body):
    signed.verify(read(signed.PUBLIC))
    require(body['source']==signature(),'Immutable recourse source hashes')
    require(body['id']==read(REG)['id']==701 and body['targets']==21*64+512
            and set(body['panels'])==set(GROUPS),'Fixed two-month physical histories')
    for g,routes in body['panels'].items():
        require(set(routes)==set(ROUTES),'Two routes separately')
        for route,panel in routes.items():
            require(set(panel)==set(ARMS),'All conversion conditions')
            for k,row in panel.items():
                require(set(row)==set(FIELDS)|{'minimum'} and np.isfinite(list(row.values())).all()
                        and 0<=row['minimum']<=row['protected']+TOL and
                        row['protected']<=row['through_terminal']+TOL and
                        row['through_terminal']<=row['two']+TOL and row['two']<=row['first']+TOL
                        and row['first']<=1.+TOL and 0<=row['end_positive']<=1. and
                        0<=row['room']<=1.+TOL and row['required_feed']==panel['unchanged']['required_feed'],
                        'Order, inventory and capacity bounds')
                for field in ('first','two','through_terminal','protected','minimum','room'):
                    require(panel['unchanged'][field]<=row[field]+TOL and
                            row[field]<=panel['shared_high'][field]+TOL,'Outer and inner bounds')
            if g=='all':
                for a,v in panel.items():
                    for key in FIELDS:
                        total=sum(GROUPS[h]*body['panels'][h][route][a][key] for h in ('q1','rest'))
                        require(abs(total/22.-v[key])<TOL,'Equal month weights')
    return signed.advance.hash_object(body)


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
