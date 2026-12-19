"""Isolate time aggregation in daily spot changes without calibrating a historical model."""
import argparse
from calendar import monthrange
from datetime import date
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.special import logsumexp

from . import lead_test_measure as m, price_clock as pc
from .record import (HERE,VERIFY,read,close,digest,measurement,require,fingerprints,check_hashes,
                     finish,private_directory)

SPEC=HERE/'lead_test_clock_scope.json'
PLAN=read(SPEC)
FILES=list(dict.fromkeys([*m.FILES,*pc.FILES,pc.OUT,SPEC,Path(__file__).resolve()]))
OUT=VERIFY/'lc_evidence_lead_test_clock_20261219.json'


def obs(base):
    evidence=pc.validate(read(pc.OUT))
    b=base/'第一阶段_产业依据与方程检验/研究复核'
    daily=measurement(b,'daily_local.csv','计算结果')
    require(len(daily)==evidence['n'] and [r['date'] for r in daily]==sorted(set(r['date'] for r in daily))
            and sum(bool(r['P']) for r in daily)==evidence['nonempty'],'Daily coverage')
    panel=pc.po.sp.sc.panel(base)
    name='月度背景.csv'
    v=pc.po.sp.sc.em
    data=m.rows(b/'第一阶段交付_20261217'/name,v.validate(read(v.OUT))['private_panels'][name])
    target,levels=m.empirical(base)
    dates=[]
    values=[]
    days=[]
    for r in data:
        key=r['month']
        group=[t for t in daily if t['date'][:7]==key and t['P']]
        p=np.array([float(t['P']) for t in group])
        require(len(p)==int(float(r['quote_days'])) and np.min(p)>0,'Prices')
        close(float(p.mean()),float(r['monthly_spot']),1e-6)
        dates.append([date.fromisoformat(t['date']) for t in group])
        values.append(p)
        days.append(monthrange(*map(int,key.split('-')))[1])
    cpi=np.log([m.pw.rates.cpi()[t['month']][0] for t in data])
    q=np.array([float(r['book_t']) for r in data])
    aug=q+np.array([float(r['net_t']) for r in data])
    require(len(q)==69 and min(aug)>0,'Volume')
    volumes=dict(national=np.diff(np.log(q)),daily_rate=np.diff(np.log(q/days)),
                 including_net=np.diff(np.log(aug)))
    release=np.log1p(np.array([float(r['first_mom_pct']) for r in panel[1:]])/100)
    require(len(release)==34 and np.isfinite(release).all(),'Released growth')
    require(np.max(abs(levels[:,0]-np.log([x.mean() for x in values])+cpi))<1e-9,
            'CPI and means')
    for j,((lo,hi),name) in enumerate(zip(m.PLAN['dates'],['early','late'],strict=True)):
        growth={k:a[lo:hi-1] for k,a in volumes.items()}
        if j:
            growth['first_release']=release
        yield name,values[lo:hi],dates[lo:hi],cpi[lo:hi],growth,target[j]


def clocks(groups):
    mid=[np.convolve(g,np.ones(5)/5,mode='valid') for g in groups]
    prices=dict(arithmetic=np.log([x.mean() for x in groups]),
                geometric=np.array([np.log(x).mean() for x in groups]),
                first=np.log([x[0] for x in groups]),last=np.log([x[-1] for x in groups]),
                first5=np.log([x[0] for x in mid]),last5=np.log([x[-1] for x in mid]),
                middle5=np.log([x[(len(x)-1)//2] for x in mid]))
    require(list(prices)==PLAN['measurements'],'Price clocks')
    return prices


def contrasts(p,q):
    v=m.shape(m.vector(p,q))
    return dict(same=float(v[2]),price_lag=float(v[3]),output_lag=float(v[4]),
                price_leads=float(v[5]),quantity_leads=float(v[6]))


def centered(x):
    return x-x.mean(axis=0)


def gap_split(prices,cpi,q):
    p=centered(np.diff(prices['arithmetic']-cpi))
    y=centered(q)
    e=centered(np.diff(prices['last']-cpi))
    g=p-e
    price=float(p@p)
    common=np.sqrt(price*(y@y))
    parts={k+l:float(u[:-1]@v[1:]/price)
           for k,u in [('end',e),('gap',g)] for l,v in [('end',e),('gap',g)]}
    close(sum(parts.values()),float(p[:-1]@p[1:]/price),1e-12)
    for k,u in [('end',e),('gap',g)]:
        parts.update({k+'_same':float(u@y/common),
                      k+'_p_leads':float(u[:-1]@y[1:]/common),
                      k+'_q_leads':float(u[1:]@y[:-1]/common)})
    close(parts['end_same']+parts['gap_same'],float(p@y/common),1.e-12)
    close(parts['end_p_leads']+parts['gap_p_leads'],float(p[:-1]@y[1:]/common),1.e-12)
    close(parts['end_q_leads']+parts['gap_q_leads'],float(p[1:]@y[:-1]/common),1.e-12)
    return parts


def diagonal(groups,prices,cpi):
    """Monthly mean log price on valid quote dates. Each increment spans two endpoints."""
    z=np.log(np.concatenate(groups))
    step=np.r_[0.,np.diff(z)]
    lengths=np.array(list(map(len,groups)))
    month=np.repeat(np.arange(len(groups)),lengths)
    mean=(np.eye(len(groups))[month]/lengths).T
    M=np.diff(np.cumsum(mean[:,::-1],axis=1)[:,::-1],axis=0)
    require(np.max(abs(M@step-np.diff(prices['geometric'])))<1e-11,'Linear aggregation')
    rows=[]
    for centered_flag in [False,True]:
        normal=(lambda x:centered(x)) if centered_flag else (lambda x:x)
        D=normal(M)
        v=D*step
        x=D@step
        nominal=normal(np.diff(prices['arithmetic']))
        actual=normal(np.diff(prices['arithmetic']-cpi))
        def lag(u):
            return float(np.sum(u[:-1]*u[1:]))
        den=float(actual@actual)
        diag=lag(v)
        off=lag(x)-diag
        nonlin=lag(nominal)-lag(x)
        cpi_gap=lag(actual)-lag(nominal)
        close(diag+off+nonlin+cpi_gap,lag(actual),1.e-12)
        rows.append(dict(center=centered_flag,n=len(x),same_day=diag/den,other_days=off/den,
            arithmetic_gap=nonlin/den,cpi_gap=cpi_gap/den,actual=lag(actual)/den,
            geometric_diagonal_ratio=diag/float(np.sum(v*v)),
            constant_variance_ratio=lag(D)/float(np.sum(D*D)),
            diagonal_var=float(np.sum(v*v)),diagonal_lag=diag))
    return rows


def draws(groups,cpi,growth):
    count=np.array(list(map(len,groups)))
    idx=np.r_[0,np.cumsum(count)]
    returns=np.abs(np.diff(np.log(np.concatenate(groups))))
    split=[]
    n=PLAN['batch']
    for seed in PLAN['seeds']:
        rng=np.random.default_rng(seed)
        require(PLAN['per_seed']%n==0,'Sign batch')
        for _ in range(PLAN['per_seed']//n):
            # Each sample has an arbitrary log level at the first observation.
            z=np.column_stack([np.zeros(n),np.cumsum(returns*rng.choice([-1.,1.],
                (n,len(returns))),axis=1)])
            geom=np.stack([z[:,i:j].mean(axis=1) for i,j in zip(idx,idx[1:])],axis=1)
            nominal=np.stack([logsumexp(z[:,i:j],axis=1)-np.log(j-i)
                              for i,j in zip(idx,idx[1:])],axis=1)
            q=centered(growth)
            batch=[np.full(n,seed,dtype=np.int64)]
            for x in [geom,nominal,nominal-cpi,z[:,idx[1:]-1]-cpi]:
                v=centered(np.diff(x,axis=1).T).T
                var=np.sum(v*v,axis=1)
                lag=np.sum(v[:,:-1]*v[:,1:],axis=1)
                scale=np.sqrt(var*(q@q))
                batch.extend([var,lag,lag/var,v@q/scale,v[:,:-1]@q[1:]/scale,v[:,1:]@q[:-1]/scale])
            split.append(np.column_stack(batch))
    arr=np.vstack(split)
    require(np.isfinite(arr).all() and len(arr)==len(PLAN['seeds'])*PLAN['per_seed'],'No sign exclusions')
    metrics=[]
    for i,k in enumerate(['geometric','arithmetic','real_arithmetic','real_endpoint']):
        var,lag,auto,same,pq,qp=arr[:,1+6*i:7+6*i].T
        item=dict(series=k,n=len(arr),ratio=float(lag.mean()/var.mean()),
                  var=float(var.mean()),lag=float(lag.mean()))
        for label,w in [('price_lag',auto),('same',same),('p_leads',pq),('q_leads',qp)]:
            item[label]=np.quantile(w,[.025,.5,.975]).tolist()
        metrics.append(item)
    return metrics,arr

def operators(dates,quote_only):
    """A one-day innovation contributes to all subsequent daily log levels."""
    months=[g[0].replace(day=1) for g in dates]
    starts=np.array([(d-months[0]).days for d in months])
    lengths=np.array([monthrange(d.year,d.month)[1] for d in months])
    n=int(lengths.sum())
    require(np.array_equal(starts,np.r_[0,np.cumsum(lengths)[:-1]]),'No gaps')
    price=np.zeros((len(lengths),n))
    quote=np.zeros(n)
    D=np.diff(np.eye(len(lengths)),axis=0)
    for j,days in enumerate(dates):
        positions=[(d-months[0]).days for d in days]
        require(min(positions)>=starts[j] and max(positions)<starts[j]+lengths[j],'Quote dates')
        price[j,positions]=1/len(positions)
        quote[positions]=1.
    available=quote if quote_only else np.ones(n)
    # Map daily averaging weights to demeaned monthly changes.
    def operator(a):
        return centered(D@np.cumsum(a[:,::-1],axis=1)[:,::-1])*available
    p=operator(price)
    schedules={'daily':np.zeros_like(price),'last':np.zeros_like(price),
               'first':np.zeros_like(price),'quotes':price}
    for j,(i,length) in enumerate(zip(starts,lengths,strict=True)):
        schedules['daily'][j,i:i+length]=1/length
        schedules['first'][j,i]=1.
        schedules['last'][j,i+length-1]=1.
    q={k:operator(v) for k,v in schedules.items()}
    # For aggregate Q measured at a single day in month j, the derivative of its
    # growth matrix is column j of the centered difference operator times I(day>=u).
    a=centered(D)
    load=np.stack([a.T@p,a[1:].T@p[:-1],a[:-1].T@p[1:]],axis=0)
    accum=np.cumsum(load*available,axis=2)
    vertices=[accum[:,j,i:i+length] for j,(i,length) in enumerate(zip(starts,lengths,strict=True))]
    for name,w in schedules.items():
        forecast=sum(x@w[j,i:i+length] for j,(x,i,length) in enumerate(
            zip(vertices,starts,lengths,strict=True)))
        require(np.max(abs(forecast-cross(p,q[name])))<1.e-10,'Monthly date basis')
    return p,q,vertices


def cross(p,q):
    return np.array([np.sum(p*q),np.sum(p[:-1]*q[1:]),np.sum(p[1:]*q[:-1])])


def fractional(vertices,c):
    """Range for c'R / R[0] with one independent date mixture per month."""
    lower=sum(np.min(x[0]) for x in vertices)
    require(lower>0,'Exposure not strictly positive')
    cap=sum(np.max(abs(c@x)) for x in vertices)/lower+1.
    endpoints=[]
    for sign in [-1.,1.]:
        left,right=-cap,cap
        mats=[np.stack([sign*(c@x),x[0]]) for x in vertices]
        for _ in range(70):
            mid=(left+right)/2
            support=sum(np.max(x[0]-mid*x[1]) for x in mats)
            if support>0:
                left=mid
            else:
                right=mid
        maximizing=[x[:,np.argmax(x[0]-left*x[1])] for x in mats]
        v=sum(maximizing)
        close(float(v[0]/v[1]),float(left),1e-10)
        endpoints.append(float(sign*left))
    return endpoints


def witness(H,b):
    # Max error in three cross-products under nonnegative response weights.
    # A normalizing scalar is absorbed into weights. Ignore Q-variance restrictions.
    f=np.r_[np.zeros(H.shape[1]),1.]
    A=np.column_stack([np.vstack([H,-H]),-np.ones(6)])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected: .*threads.*',
                                category=OptimizeWarning)
        out=linprog(f,A_ub=A,b_ub=np.r_[b,-b],method='highs',
                    options={'threads':1,'primal_feasibility_tolerance':1e-9,
                             'dual_feasibility_tolerance':1e-9})
    require(out.success,'Delay cone')
    z=out.ineqlin.marginals[:3]-out.ineqlin.marginals[3:]
    # Confirm the dual support in the scaled and original clocks.
    ratio=np.max(z@H)
    coeff=np.maximum(0.,out.x[:-1])
    upper=float(max(abs(H@coeff-b)))
    lower=max(0.,float(z@b))
    require(abs(z).sum()<1+1.e-9 and ratio<1.e-9 and abs(lower-upper)<1e-7,'Delay support')
    return dict(lower=lower,upper=upper,support=z.tolist(),primal=coeff.tolist(),
                max_support=float(ratio))


def analytical(dates,actual):
    bounds=[]
    cases=[]
    cone=[]
    for design in ['calendar','quote']:
        p,q,v=operators(dates,design=='quote')
        endpoints={}
        for label,c in [('sum',[0,1,1]),('asymmetry',[0,1,-1]),
                        ('price_leads',[0,1,0]),('quantity_leads',[0,0,1])]:
            endpoints[label]=fractional(v,np.asarray(c))
        bounds.append(dict(clock=design,**endpoints))
        for k,y in q.items():
            z=m.shape(m.vector(p,y))
            cases.append(dict(clock=design,quantity=k,rho_coefficient=float(z[2]),
                      price_lag=float(z[3]),quantity_lag=float(z[4]),
                      price_leads=float(z[5]/z[2]),quantity_leads=float(z[6]/z[2])))
        if design=='calendar':
            y=q['daily']
            norm=np.linalg.norm(p)*np.linalg.norm(y)
            cols=np.column_stack([cross(p[:,:len(p.T)-d],y[:,d:])/norm for d in range(91)])
            for cap in [0,7,14,21,30,45,60,90]:
                h=cols[:,:cap+1]
                for name,b in actual.items():
                    result=witness(h,b)
                    cone.append(dict(clock=name,delay=cap,**result))
    return bounds,cases,cone


def window(name,groups,dates,cpi,growth,target):
    prices=clocks(groups)
    moments=[]
    signals={}
    for key,x in prices.items():
        for mode,v in [('real',x-cpi),('nominal',x)]:
            for label,q in growth.items():
                r=contrasts(np.diff(v),q)
                moments.append(dict(window=name,series=key,deflation=mode,measure=label,**r))
                if (mode=='real' and key=='arithmetic') or (mode=='nominal' and key=='geometric'):
                    if label=='national':
                        signals[mode]=np.array([r['same'],r['price_leads'],r['quantity_leads']])
    require(np.max(abs(signals['real']-np.asarray(target['shape'])[[2,5,6]]))<1e-9,'Clock input')
    bounds,cases,cone=analytical(dates,signals)
    shares=gap_split(prices,cpi,growth['national'])
    decomp=diagonal(groups,prices,cpi)
    summaries,sim=draws(groups,cpi,growth['national'])
    ranks=[dict(window=name,rank=k,**contrasts(np.diff(np.log(x)-cpi),growth['national']))
           for k,x in pc.common(groups)]
    spans={k:[min(x[k] for x in ranks),max(x[k] for x in ranks)]
           for k in ('same','price_lag','price_leads','quantity_leads')}
    ratios=[]
    for x in moments:
        u,w=x['price_leads'],x['quantity_leads']
        if abs(x['same'])<=1e-12:
            continue
        ratios.append(dict(window=name,series=x['series'],deflation=x['deflation'],
                 measure=x['measure'],total=(u+w)/x['same'],asymmetry=(u-w)/x['same']))
    stats=dict(months=len(groups),quotes=sum(map(len,groups)),target=target,moments=moments,
               controls=cases,bounds=bounds,split=shares,diagonal=decomp,signs=summaries,
               ranks=len(ranks),ranges=spans,delay=[{k:x[k] for k in ('clock','delay','lower','upper')}
                                                   for x in cone],
               ratios=[x for x in ratios if x['series'] in ('arithmetic','geometric','last')])
    return stats,sim,dict(ranks=ranks,ratios=ratios,
                      delay=[dict(window=name,**r) for r in cone],moments=moments)


def run(base,out):
    hashes=fingerprints(FILES)
    result={}
    tables={}
    simulations={}
    for row in obs(base):
        name=row[0]
        metrics,draw,tabs=window(*row)
        result[name]=metrics
        simulations[name]=draw
        for k,v in tabs.items():
            tables.setdefault(k+'.csv',[]).extend(v)
    out=private_directory(out)
    with (out/'signs.npz').open('xb') as f:
        np.savez_compressed(f,**simulations)
    r=dict(sha256_lf=hashes,summary=result,archive=digest(out/'signs.npz'))
    validate(r)
    return finish(out,r,tables)


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    require(z.keys()=={'early','late'} and sum(t['quotes'] for t in z.values())==1396,
            'Coverage')
    for window,t in z.items():
        require(len(t['controls'])==8 and len(t['delay'])==16 and
                len(t['moments'])==(42 if window=='early' else 56) and len(t['signs'])==4 and
                all(0<=x['upper'] and abs(x['upper']-x['lower'])<1e-7 for x in t['delay']),
                'Reported schedules')
        for v in t['diagonal']:
            close(v['actual'],v['same_day']+v['other_days']+v['arithmetic_gap']+v['cpi_gap'],1.e-12)
        parts=t['split']
        close(sum(parts[k] for k in ['endend','endgap','gapend','gapgap']),
              t['target']['shape'][3],1e-9)
        for item in t['bounds']:
            for k in ['sum','asymmetry','price_leads','quantity_leads']:
                require(item[k][0]<=item[k][1]+1e-10,'Exposure range')
        require(all(x['n']==len(PLAN['seeds'])*PLAN['per_seed'] for x in t['signs']),'Sign count')
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        cli.add_argument('--'+k,type=Path)
    x=cli.parse_args()
    require(bool(x.base)==bool(x.out),'Both directories')
    r=run(x.base,x.out) if x.base else read(OUT)
    z=validate(r)
    if x.base and OUT.exists():
        require(read(OUT)==r,'Different result, retain for review')
    print(z['late']['diagonal'])
