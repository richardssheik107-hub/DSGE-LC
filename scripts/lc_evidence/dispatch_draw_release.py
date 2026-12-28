"""#684. Population covariance of one realized row per target, without stitching stocks."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_attribution_release as prior, dispatch_draw_moments as exact,
               dispatch_draw_shared as shared, dispatch_draw_count as count)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_draw_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_draw_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*exact.FILES,*shared.FILES,*count.FILES,
                         REG,Path(__file__).resolve()]))
test=prior.test
titles=test.intent.titles
TOL=test.TOL
LAWS=('independent','calendar')
EVENTS=('positive','steel','primary','eleven','all_builds','joint')


def signature():
    return test.advance.hash_object(fingerprints(FILES))


def window(day):
    y,m=map(int,day.split('-'))
    return y*12+m


def cov(pairs):
    z=pairs-pairs.mean(axis=1,keepdims=True)
    return (z[:,:,0]*z[:,:,1]).mean(1)


def rank(pairs):
    """Explicit feasible couplings for the weaker marginal-only comparison."""
    y=[]
    size=max(map(len,pairs))
    for row in pairs:
        p,q=((row-row.mean(0))/row.std(0)).T
        require(np.isfinite(p+q).all() and size%len(p)==0,'Nondegenerate rank coupling')
        index=np.argsort(np.stack([p,q,p+q,p-q]),axis=1,kind='stable')
        y.append(np.repeat(row[index],size//len(p),axis=1))
    return {k:float(cov(np.stack([v[i] for v in y],axis=1)).mean())
            for i,k in enumerate(('price','quantity','sum','difference'))}


def analytic(pairs,endings):
    n=len(pairs)
    b=np.stack([r.mean(0) for r in pairs])
    dev=[r-v for r,v in zip(pairs,b,strict=True)]
    within=np.mean([r.T@r/len(r) for r in dev],axis=0)
    between=float(cov(b[None])[0])
    ind=exact.exact(pairs)
    calendar=shared.exact(pairs,endings)
    start=np.array(endings)-np.array([1 if len(r)==64 else 2 for r in pairs])
    overlap=np.asarray(endings)[:,None]>=start[None,:]
    overlap=overlap&overlap.T&~np.eye(n,dtype=bool)
    sd=np.sqrt([[np.mean(r[:,k]**2) for k in range(2)] for r in dev])
    radius=float(sd[:,0]@overlap@sd[:,1])/n**2
    center=between+float(within[0,1])/2
    width=float(np.sqrt(within[0,0]*within[1,1]))/2
    require(abs(ind['mean']-(between+(1.-1./n)*within[0,1]))<1.e-12,'Independent first moment')
    return dict(independent=ind['mean'],variance=ind['variance'],calendar=calendar,
                local_interval=[ind['mean']-radius,ind['mean']+radius],
                any_interval=[center-width,center+width],rank=rank(pairs))


def events(samples,truth):
    stock=[y[:,2]>TOL for y in samples]
    builds=truth[:,2]>TOL
    both=[np.all((test.sign(y)==test.sign(t))&(abs(y-t)<=.01),axis=1)
          for y,t in zip(samples,truth,strict=True)]
    return stock,builds,both


def probabilities(stock,builds,both,endings,linked):
    support=count.pmf(stock,endings,linked)
    selected=[x for x,b in zip(stock,builds,strict=True) if b]
    dates=[d for d,b in zip(endings,builds,strict=True) if b]
    all_builds=count.pmf(selected,dates,linked)[-1]
    joint=count.pmf(both,endings,linked)
    return dict(eleven=float(support[11:].sum()),all_builds=float(all_builds),
                joint=float(joint[1:].sum()),mean_builds=float(np.arange(len(support))@support),
                max_builds=int(np.flatnonzero(support)[-1]),max_joint=int(np.flatnonzero(joint)[-1]))


def runs(samples,truth,observed,endings,spec):
    pairs=[v[:,:2] for v in samples]
    stock,builds,both=events(samples,truth)
    require(builds.sum()==11 and all(np.isfinite(y).all() for y in samples),'Original stock history')
    result=analytic(pairs,endings)
    rng=np.random.Generator(np.random.PCG64(spec['seed']))
    n,k=spec['paths'],spec['chunk']
    span=endings[-1]-endings[0]+3
    require(n%(2*k)==0,'Two equal halves')
    out={}
    for law in LAWS:
        linked=law=='calendar'
        objective=np.empty(n)
        success=np.zeros((n,len(EVENTS)),bool)
        for start in range(0,n,k):
            group=slice(start,start+k)
            if linked:
                digits=rng.integers(8,size=(k,span),dtype=np.int8)
                addr=shared.indices(digits,pairs,endings)
            else:
                addr=rng.integers([len(r) for r in pairs],size=(k,len(pairs)))
            def sample(rows):
                return np.stack([r[a] for r,a in zip(rows,addr.T,strict=True)],axis=1)
            value=cov(sample(pairs))
            flag=sample(stock)
            objective[group]=value
            success[group]=np.column_stack([value>TOL,value>=observed[0],value>=observed[1],
                                             flag.sum(1)>=11,flag[:,builds].all(1),sample(both).any(1)])
        prob=success.mean(0)
        true=probabilities(stock,builds,both,endings,linked)
        out[law]=dict(analytic=true,mc_mean=float(objective.mean()),mc_sd=float(objective.std(ddof=1)),
                      mean_se=float(objective.std(ddof=1)/np.sqrt(n)),
                      quantile=np.quantile(objective,[.05,.5,.95]).tolist(),
                      probability=dict(zip(EVENTS,prob.tolist(),strict=True)),
                      probability_se=dict(zip(EVENTS,np.sqrt(prob*(1.-prob)/n).tolist(),strict=True)),
                      halves=success.reshape(2,n//2,-1).mean(1).tolist())
    return dict(exact=result,draw=out)


def project(base,root):
    stamp=signature()
    prior.verify(read(prior.PUBLIC))
    truth,_=test.advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    native=prior.process.clock.observed(base)
    p,q=truth[:,:2].T
    h=sum(native[k] for k in test.intent.ROUTES)
    observed=[float(prior.covariance(p,v)) for v in (q,h)]
    market,_=titles.inputs(root)
    endings=[window(d) for d in titles.DAYS]
    spec=read(REG)
    panels={a:runs(x,truth,observed,endings,spec) for a,x in market.items()}
    result=dict(id=684,source=stamp,observed=observed,panels=panels)
    verify(result)
    return result


def verify(body):
    old=read(prior.PUBLIC)
    prior.verify(old)
    ref=read(test.intent.spot.PUBLIC)
    spec=read(REG)
    n=spec['paths']
    require(body['id']==spec['id']==684 and body['source']==signature() and n==262144 and
            spec['seed']==202612280684 and spec['chunk']==2048 and set(body['panels'])==set(titles.ARMS),
            'Registered arms and random generator')
    for key,val in zip(('steel','primary'),body['observed'],strict=True):
        require(abs(old['observed'][key]['total']-val)<1.e-9,'Same measured covariance')
    for arm,row in body['panels'].items():
        r=row['exact']
        base=ref['panels'][arm]
        center=base['between']['cov'][0][1]+21./22.*base['within']['cov'][0][1]
        lo,hi=r['any_interval']
        left,right=r['local_interval']
        require(abs(center-r['independent'])<=1.e-12 and abs(center-(left+right)/2)<1.e-12 and
                left-1.e-12<=r['calendar']<=right+1.e-12 and
                all(lo-1.e-12<=z<=hi+1.e-12 for z in (r['calendar'],center,*r['rank'].values()))
                and len(r['rank'])==4 and r['variance']>0. and set(row['draw'])==set(LAWS),
                'Exact covariance restrictions')
        for law,data in row['draw'].items():
            p=data['probability']
            e=data['probability_se']
            expected=data['analytic']
            require(data['mc_sd']>0 and abs(data['mc_sd']/np.sqrt(n)-data['mean_se'])<1.e-15 and
                    abs(data['mc_mean']-r[law])<=8*data['mean_se'] and
                    (law!='independent' or abs(data['mc_sd']**2/r['variance']-1.)<.04) and
                    data['quantile']==sorted(data['quantile']) and set(p)==set(e)==set(EVENTS) and
                    0<=expected['mean_builds']<=expected['max_builds']<=22 and 0<=expected['max_joint']<=22,
                    'Simulation and first two independent moments')
            half=np.array(data['halves'])
            require(half.shape==(2,len(EVENTS)) and np.all((half>=0.)&(half<=1.)),'Two integration blocks')
            for j,k in enumerate(EVENTS):
                require(0<=p[k]<=1 and p[k]==half[:,j].mean() and
                        abs(e[k]**2-p[k]*(1-p[k])/n)<1.e-16,'Bernoulli integration error')
                if k in expected:
                    q=expected[k]
                    require(0<=q<=1 and abs(q-p[k])<=8*np.sqrt(q*(1.-q)/n)+1./n,
                            'Exact count probability and simulated frequency')
    return test.advance.hash_object(body)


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
