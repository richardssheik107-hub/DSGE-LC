"""Account for the observed price-quantity sign by production route, common-month coverage and persistence."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import pq_replay as setup
from .record import (VERIFY,read,require,close,finish,private_directory,fingerprints,check_hashes)

FILES=[*setup.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_pq_routes_20261219.json'
PLAN=setup.PLAN
ROUTES=('sc','mica','salt','recycle')


def meanlog(x):
    a,b=x[:-1],x[1:]
    require(np.min(x)>0,'Log domain')
    z=(b-a)/a
    return a*np.divide(z,np.log1p(z),out=np.ones_like(z),where=z!=0)


def corr(p,q):
    x=p-p.mean(axis=-1,keepdims=True)
    y=q-q.mean(axis=-1,keepdims=True)
    return (x*y).sum(axis=-1)/np.sqrt((x*x).sum(axis=-1)*(y*y).sum(axis=-1))


def contrasts(x,y):
    p=x-x.mean()
    q=y-y.mean()
    return dict(n=len(x),corr=float(corr(x,y)),R=float((p@q)/(q@q)),S=float((p@q)/(p@p)),
        sd_p=float(x.std(ddof=1)),sd_q=float(y.std(ddof=1)),persistence_p=float(corr(x[1:],x[:-1])),
        persistence_q=float(corr(y[1:],y[:-1])),p_leads=float(corr(x[:-1],y[1:])),
        q_leads=float(corr(x[1:],y[:-1])))


def boot(p,q):
    result=[]
    for m,seed in zip(PLAN['blocks'],PLAN['seeds'],strict=True):
        n=len(p)
        g=np.random.default_rng(seed)
        loc=g.integers(n,size=(PLAN['draws'],(n+m-1)//m))
        idx=((loc[:,:,None]+np.arange(m))%n).reshape(len(loc),-1)[:,:n]
        x,y=p[idx],q[idx]
        r=corr(x,y)
        u=x-x.mean(axis=1,keepdims=True)
        v=y-y.mean(axis=1,keepdims=True)
        ratios=(u*v).sum(axis=1)/(v*v).sum(axis=1)
        require(np.isfinite(r).all() and np.isfinite(ratios).all(),'No silent bootstrap exclusions')
        result.append(dict(m=m,n=n,seed=seed,B=len(r),low=float(np.quantile(r,.025)),
            high=float(np.quantile(r,.975)),nonpositive=int(sum(r<=0)),
            r_low=float(np.quantile(ratios,.025)),r_high=float(np.quantile(ratios,.975))))
    return result


def rounded(coeff,rate):
    # Inner product with changes in log utilization. Each endpoint enters with
    # the sum of its two adjacent weights. A common level cannot be changed twice.
    w=np.r_[-coeff[0],coeff[:-1]-coeff[1:],coeff[-1]]
    a,b=np.log(rate-.005),np.log(rate+.005)
    lo=float(np.minimum(w*a,w*b).sum())
    hi=float(np.maximum(w*a,w*b).sum())
    close(lo,float(coeff@np.diff(np.where(w<0,b,a))),1.e-12)
    close(hi,float(coeff@np.diff(np.where(w<0,a,b))),1.e-12)
    return lo,hi


def split(p,target,components,rates,mask,mode):
    y=np.diff(np.log(target))
    a,b=p[mask],y[mask]
    d=np.zeros_like(y)
    d[mask]=(a-a.mean())/np.sqrt(np.sum((a-a.mean())**2)*np.sum((b-b.mean())**2))
    total=meanlog(target)
    contrasts={}
    values={}
    def put(name,x,lo=None,hi=None):
        z=float(d@x)
        contrasts[name]=dict(case=mode,part=name,n=len(a),contribution=z,
                             low=z if lo is None else lo,high=z if hi is None else hi)
        values[name]=x
    for key,xi in components.items():
        raw=np.diff(xi)/total
        put(key,raw)
        if key in rates:
            rate=rates[key]
            w=meanlog(xi)/total
            u=w*np.diff(np.log(rate))
            v=w*np.diff(np.log(xi/rate))
            require(np.max(abs(raw-u-v))<1.e-14,'Route decomposition')
            lo,hi=rounded(d*w,rate)
            put(key+'_use',u,lo,hi)
            put(key+'_base',v,float(d@raw)-hi,float(d@raw)-lo)
    tail=target-sum(components.values())
    put('unallocated',np.diff(tail)/total)
    put('all',y)
    for key in ['use','base']:
        parts=[name+'_'+key for name in rates]
        put('sum_'+key,sum(values[name] for name in parts),
            sum(contrasts[name]['low'] for name in parts),sum(contrasts[name]['high'] for name in parts))
    require(np.max(abs(sum(values[k] for k in [*components,'unallocated'])-y))<1.e-13,'Adding up')
    close(sum(contrasts[k]['contribution'] for k in [*components,'unallocated']),float(corr(a,b)),1.e-12)
    return list(contrasts.values()),{k:v*d for k,v in values.items()}


def compute(data):
    def vector(key):
        return np.array([float(row[key]) if row[key] else np.nan for row in data])
    dates=[r['month'] for r in data]
    p=np.diff(np.log(vector('monthly_spot')/vector('cpi')))
    y=np.diff(np.log(vector('book_t')))
    primary=contrasts(p,y)
    close(primary['corr'],setup.po.validate(read(setup.po.OUT))['target']['corr'],1.e-12)
    daily=np.array([monthrange(int(t[:4]),int(t[5:]))[1] for t in dates[2:]])
    pieces={k:vector(k+'_t')[2:] for k in ROUTES}
    u={k:vector(k+'_pct')[2:]/100 for k in ROUTES[:3]}
    require(np.all(abs(sum(pieces.values())-vector('case_t')[2:])<=1.001),'Process coverage')
    months=dates[3:]
    month_num=np.array([int(t[-2:]) for t in months])
    length=len(months)
    keep=np.ones(length,dtype=bool)
    masks={'main':keep,'exclude_feb_mar':~np.isin(month_num,[2,3]),
           'first':np.arange(length)<16,'second':np.arange(length)>=16}
    for width in [1,3]:
        for i in range(length-width+1):
            ok=keep.copy()
            ok[i:i+width]=False
            masks[f'drop{width}_{months[i]}']=ok
    table=[]
    detail=[]
    for key in ('book','case','daily'):
        denominator=daily if key=='daily' else 1.
        q=vector('case_t' if key=='case' else 'book_t')[2:]/denominator
        for name,mask in masks.items():
            out,v=split(p[2:],q,{k:x/denominator for k,x in pieces.items()},u,mask,key+'_'+name)
            table.extend(out)
            if name=='main':
                for j,t in enumerate(months):
                    detail.append(dict(target=key,month=t,**{k:float(x[j]) for k,x in v.items()}))
    summary=[r for r in table if r['case'] in ['book_main','case_main','daily_main','book_exclude_feb_mar',
             'book_first','book_second']]
    bounds=[]
    for width in [1,3]:
        for part in [*ROUTES,'sum_use','sum_base','all']:
            z=[r['contribution'] for r in table if r['part']==part and r['case'].startswith(f'book_drop{width}_')]
            bounds.append(dict(width=width,part=part,n=len(z),lo=min(z),hi=max(z)))
    # Price changes and aggregate variation with observable cuts. No unconditional
    # identification of the shock or of an output elasticity from these contrasts.
    proxies=[]
    for key in ('lfp_t','installed_gwh','ore','real_cost','net_t'):
        level=vector(key)
        if key=='ore':
            level=level/vector('cpi')
        x=np.diff(np.log(level))
        use=np.isfinite(x)
        def residual(a):
            z=np.column_stack([np.ones(use.sum()),x[use]])
            return a[use]-z@np.linalg.lstsq(z,a[use],rcond=None)[0]
        proxies.append(dict(proxy=key,n=int(use.sum()),pq=float(corr(p[use],y[use])),
            px=float(corr(p[use],x[use])),qx=float(corr(y[use],x[use])),
            residual_corr=float(corr(residual(p),residual(y)))))
    extremes=[]
    for part in ['all','sc','mica','salt','recycle']:
        z=sorted([d for d in detail if d['target']=='book'],key=lambda d:d[part])
        extremes.append(dict(part=part,largest=z[-1]['month'],hi=z[-1][part],smallest=z[0]['month'],lo=z[0][part]))
    return dict(primary=primary,boot=boot(p,y),summary=summary,bounds=bounds,proxies=proxies,
                extremes=extremes),{'contributions.csv':table,'by_month.csv':detail,'partials.csv':proxies}


def validate(v):
    check_hashes(v,FILES)
    z=v['summary']
    require(v['plan']==PLAN and z['primary']['n']==34 and len(z['boot'])==4 and
            len(z['summary'])==84 and len(z['bounds'])==14,'Coverage')
    for label in {r['case'] for r in z['summary']}:
        g={r['part']:r for r in z['summary'] if r['case']==label}
        for terms in [[*ROUTES,'unallocated'],['sum_use','sum_base','recycle','unallocated']]:
            close(sum(g[k]['contribution'] for k in terms),g['all']['contribution'],1.e-11)
        require(all(x['low']-1e-10<=x['contribution']<=x['high']+1e-10 for x in g.values()),'Rounding bounds')
    return z


def run(base,out):
    sig=fingerprints(FILES)
    z,t=compute(setup.po.sp.sc.panel(base))
    v=dict(plan=PLAN,sha256_lf=sig,summary=z)
    validate(v)
    return finish(private_directory(out),v,t)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ['base','out']:
        cli.add_argument('--'+key,type=Path)
    a=cli.parse_args()
    require(bool(a.base)==bool(a.out),'Use both paths')
    print(validate(run(a.base,a.out) if a.base else read(OUT))['primary'])
