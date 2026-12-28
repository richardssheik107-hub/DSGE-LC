"""#678. Calendar cross accounts and influence checks on two distinct samples."""
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
from . import dispatch_process_release as process, delivery_market as market
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_attribution_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_attribution_20261228.json'
FILES=list(dict.fromkeys([*process.FILES,process.PUBLIC,*market.FILES,REG,Path(__file__).resolve()]))
test=process.test
ARMS=test.ARMS
WINDOWS={'all':22,'regular':20,'first':13,'last':9}
TOL=test.TOL
SIDES=('plan','spod')


def signature():
    return test.advance.hash_object(fingerprints(FILES))


def series(base,truth,observed):
    days=test.advance.DAYS
    a,b=[market.panel(base.parent,ed) for ed in ('A','B')]
    fields=('spot','steel','stock','basis','prev','g','signal')
    u,v=[np.array([[x[d][k] for k in fields] for d in days]) for x in (a,b)]
    np.testing.assert_array_equal(u,v)
    test.advance.trace.same(u[:,:4],truth)
    test.advance.trace.same(u[:,5],observed['plan'])
    return u[:,4],u[:,6]


def covariance(x,y):
    return test.moments(x).T@test.moments(y)/len(x)


def joint(p,q,basis,plan):
    """Time split: prices by previous forward; volumes by announced schedule."""
    a=np.column_stack([basis,p-basis])
    b=np.column_stack([plan,q-plan])
    c=covariance(a,b)
    require(abs(c.sum()-covariance(p,q))<=1.e-12,'Exact price/quantity split')
    return dict(cross=c.tolist(),cov=float(c.sum()))


def influence(prices,volumes,errors):
    n=len(prices)
    v={}
    require(volumes.shape==(n,2) and all(x.shape[0]==n for x in errors),'Same dates')
    for name,e in zip(SIDES,errors,strict=True):
        u=e.sum(1)
        divisor=u@u
        require(divisor>0.,'Nonzero model error')
        v[name]=float(e[:,0]@u/divisor)
    for k in (1,2):
        omit=np.array([np.isin(np.arange(n),pair,invert=True) for pair in combinations(range(n),k)])
        size=n-k
        signs=((omit@(prices[:,None]*volumes))/size
               -(omit@prices)[:,None]*(omit@volumes)/size**2)
        out=dict(n=len(omit),positive=(signs>TOL).sum(0).tolist(),negative=(signs< -TOL).sum(0).tolist())
        for name,e in zip(SIDES,errors,strict=True):
            u=e.sum(1)
            den=omit@(u**2)
            require((den>0.).all(),'Every retained subsample informative')
            scores=(omit@(e*u[:,None]))/den[:,None]
            require(np.allclose(scores.sum(1),1.,rtol=0.,atol=1.e-10),'Same MSE after deletion')
            out[name]=dict(majority=int((scores[:,0]>.5).sum()),
                           largest=int((scores[:,0]>scores[:,1:].max(1)).sum()),
                           lower=float(scores[:,0].min()),upper=float(scores[:,0].max()))
        v['drop'+str(k)]=out
    return v


def split(p,q,build):
    vals=[float(covariance(p[b],q[b])) for b in (build,~build)]
    weight=build.mean()
    conditional=vals[0]*weight+vals[1]*(1.-weight)
    across=float(weight*(1-weight)*(p[build].mean()-p[~build].mean())*(q[build].mean()-q[~build].mean()))
    require(abs(across+conditional-covariance(p,q))<=1.e-12,'Within and across observed build groups')
    return dict(build=vals[0],other=vals[1],across=across,total=float(conditional+across))


def project(base,root):
    stamp=signature()
    process.verify(read(process.PUBLIC))
    truth,m,accounts=test.inputs(base,root)
    observed=test.clock.observed(base)
    prev,signal=series(base,truth,observed)
    p,q=truth[:,:2].T
    plan=observed['plan']
    native=process.clock.observed(base)
    routes=np.column_stack([native[k] for k in test.intent.ROUTES])
    actual=np.column_stack([q,routes.sum(1)])
    groups=dict(all=np.ones(22,bool),regular=~observed['expanded'],first=np.arange(22)<13,last=np.arange(22)>=13)
    builds=truth[:,2]>TOL
    require(builds.sum()==11 and list(test.advance.DAYS[:13])==list(market.WINDOWS['through_sep25']),
            'Original split and positive physical stock dates')
    real=dict(steel=split(p,q,builds),primary=split(p,actual[:,1],builds),
              prior=joint(p,q,prev,plan),preannouncement=joint(p,q,prev+signal,plan))
    results={}
    for a in ARMS:
        z=accounts[a]
        mx,my=m[a][:,:2].T
        errors=(np.column_stack((z[:,4]-plan,my-z[:,4]-q+plan)),z[:,8:11]-routes)
        test.advance.trace.same(errors[0].sum(1),my-q)
        test.advance.trace.same(errors[1].sum(1),my-actual[:,1])
        out=dict(paired=joint(mx,my,z[:,0],z[:,4]),groups=split(mx,my,builds))
        for k,b in groups.items():
            out[k]=influence(p[b],actual[b],[e[b] for e in errors])
        results[a]=out
    body=dict(id=678,source=stamp,observed=test.reported(real),panels=test.reported(results))
    verify(body)
    return body


def verify(body):
    later=read(process.PUBLIC)
    process.verify(later)
    plans=read(test.PUBLIC)
    intent=read(test.intent.PUBLIC)
    require(body['id']==read(REG)['id']==678 and body['source']==signature()
            and set(body['panels'])==set(ARMS),'Matched decompositions')
    for a,z in body['panels'].items():
        for g in ('between','within'):
            row=intent['panels'][a][g]
            require(all(set(row['same'][k])==set(row[k]) and all(type(u) is int and 0<=u<=22
                for u in row['same'][k].values()) for k in ('price','quantity')),'Stability checks')
        for g in ('all','build'):
            require(all(later['panels'][a][g]['steel'][k][3]==later['panels']['D'][g]['steel'][k][3]
                        for k in ('mae','mse','hits')),'Actual survey difference invariant')
        for k,n in WINDOWS.items():
            for j in (1,2):
                d=z[k]['drop'+str(j)]
                count=n if j==1 else n*(n-1)//2
                require(d['n']==count and all(0<=u<=count for u in d['positive']+d['negative'])
                        and all(0<=d[v]['majority']<=count and 0<=d[v]['largest']<=count and
                                d[v]['lower']<=d[v]['upper'] for v in SIDES),'All deletions')
        pm=plans['panels'][a]['all']
        rm=later['panels'][a]['all']['primary']
        for group,ref in zip(SIDES,(pm,rm),strict=True):
            require(abs(z['all'][group]*ref['mse'][-1]-ref['contribution']['mean'][0])<=3.e-9,
                    'Reported full sample allocations')
        for x,v in ((z['paired'],pm['model_cov'][-1]),(body['observed']['prior'],pm['market_cov'][-1]),
                    (body['observed']['preannouncement'],pm['market_cov'][-1])):
            require(abs(x['cov']-v)<=1.e-9 and abs(np.sum(x['cross'])-v)<=3.e-9,'Calendar cross account')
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
