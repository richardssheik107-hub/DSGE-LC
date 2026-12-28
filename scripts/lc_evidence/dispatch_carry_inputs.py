"""#676–677. Aggregate inventory marginal costs and physical supply constraints."""
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_carry_states as states, dispatch_carry_terms as terms,
               dispatch_capacity_supply as supply, dispatch_cohort_release as orders)
from .record import require

FILES=list(dict.fromkeys([*states.FILES,*terms.FILES,*supply.FILES,*orders.FILES,orders.PUBLIC,
                          Path(__file__).resolve()]))
titles=orders.titles
advance=titles.advance
same=titles.same


def extra(t,parent,here,next_period):
    x,z=here
    f=next_period[1]
    s=supply.measure(t,x[:,:27],z)
    m=t.m
    q,p=parent['q'],parent['spot']
    n=len(q)
    activity=np.column_stack([z['a_'+r] for r in supply.ROUTES])
    own=m.usable*m.other*activity
    joint=own.copy()
    joint[:,:2]=np.minimum(own[:,:2],s['ore_available'])
    total=s['toll'].sum(1)
    cap=total+own.sum(1)
    feed=total+joint.sum(1)
    same(cap,z['q']+s['room_signed'].sum(1))
    require(np.all(feed<=cap+1.e-10) and np.all(feed>=z['q']-3.e-8),'Ordered production bounds')
    a,d=m.p.inventory_survival,m.share
    index=d*(f['q']-f['client']-f['earmarked']-f['inv'])
    cost=a*(1.-d)
    due=cost*np.repeat(z['inv'],8)
    same(f['U'],m.u*np.maximum(index-due,0.))
    discount=m.p.beta*(z['consumption'][:,None,1]/f['consumption'][:,1].reshape(n,8))**m.p.gamma[1]
    return dict(slots=cap/q,feed=feed/q,toll=total/q,
                original=z['inv']/q,index=index.reshape(n,8)/q[:,None],
                unit=np.full(n,cost),weight=discount*(cost*m.u*q/p)[:,None]/8)


def gather(base,root,panels):
    a=advance.complete(advance.release,root)
    b=advance.complete(titles.revoke.release,root)
    s=titles.joint.release.review(root)
    seq=advance.release.stream(base,root,a)
    tables={arm:[] for arm in titles.ARMS}
    worst=0.
    for i,day in enumerate(titles.DAYS):
        chunk={k:[] for k in tables}
        for k in range(8):
            date,pair,j,t,x,v,prob,tree=next(seq)
            require((date,pair)==(day,k),'Chronological pairing')
            path,_,tag,_=s[day,k]
            dest,_,seal,_=b[day,k]
            groups=states.levels(t,x,v,j,prob,*tree,*titles.joint.solve.load(path,tag['sha'],4-j),
                                 *titles.revoke.release.solve.load(dest,seal['sha'],j),extra=extra)
            for arm,(p,z,f,e) in groups.items():
                cost=terms.terms(t.m,p,z,f)
                worst=max(worst,float(cost['err'].max()))
                trace=np.column_stack((p['plant_stock'],p['inv'],z['plant_stock'],z['inv'],z['picked'],
                                      z['ds'],z['q']))/p['q'][:,None]
                chunk[arm].append(dict(**cost,**e,trace=trace))
        for arm,rows in chunk.items():
            arr={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
            same(arr.pop('trace'),panels[arm][i][:,[0,3,4,7,10,11,12]])
            tables[arm].append(arr)
    require(next(seq,None) is None,'All original dated trees')
    return tables,worst
