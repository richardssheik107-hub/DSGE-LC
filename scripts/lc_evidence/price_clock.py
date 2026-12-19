"""How much can the timing of the monthly spot measurement explain?"""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import price_masks as source
from .record import (HERE,VERIFY,check_hashes,close,fingerprints,finish,
                     measurement,private_directory,read,require,rows)

SCOPE=HERE/'price_clock_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_price_clock_20261219.json'
FILES=[*source.FILES,source.OUT,SCOPE,Path(__file__).resolve()]
po=source.po


def coefficients(g):
    q=g-g.mean()
    require(q@q>0,'Nonconstant growth')
    return np.diff(np.eye(len(g)+1),axis=0).T@q/(q@q)


def common(series):
    # The same quantile of eligible positions in every month.
    cuts=sorted({Fraction(i,len(t)) for t in series for i in range(len(t))})
    for f in cuts:
        yield str(f),np.array([x[int(f*len(x))] for x in series])


def examine(series,cpi,g,mode,horizon):
    u=coefficients(g)
    lo=np.log([np.min(x) for x in series]/cpi)
    hi=np.log([np.max(x) for x in series]/cpi)
    least=float(u@np.where(u>0,lo,hi))
    greatest=float(u@np.where(u<0,lo,hi))
    for k,goal in [(1,least),(-1,greatest)]:
        fit=linprog(k*u,bounds=list(zip(lo,hi)),method='highs')
        require(fit.success,'Time envelope LP')
        close(k*fit.fun,goal,1e-10)
    scores=[]
    for t,arr in common(series):
        r=np.log(arr/cpi)
        z=float(u@r)
        close(z,np.cov(np.diff(r),g)[0,1]/np.var(g,ddof=1),1e-10)
        scores.append(dict(mode=mode,horizon=horizon,rank=t,slope=z,
                           corr=float(np.corrcoef(np.diff(r),g)[0,1])))
    y=[r['slope'] for r in scores]
    # Jensen gap for log E[x] - E[log x] belongs to [0,(log hi - log lo)^2/8].
    err=(hi-lo)**2/8
    a=max(least,min(y)+float(np.minimum(0,u)@err))
    b=min(greatest,max(y)+float(np.maximum(0,u)@err))
    require(least-1e-10<=a<=min(y)+1e-10 and max(y)-1e-10<=b<=greatest+1e-10,'Bound order')
    report=dict(mode=mode,horizon=horizon,ranks=len(y),lo_common=min(y),hi_common=max(y),
          lo_independent=least,hi_independent=greatest,lo_mixture=a,hi_mixture=b,
          corr_min=min(r['corr'] for r in scores),corr_max=max(r['corr'] for r in scores))
    return report,scores


def by_day(dates,prices,k):
    return np.array([p[max(0,np.searchsorted(d,k,side='right')-1)] for d,p in zip(dates,prices)])


def compute(base):
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    panel=po.sp.sc.panel(base)
    panel_dates=[r['month'] for r in panel]
    first=po.sp.sc.em
    records=first.validate(read(first.OUT))['private_panels']
    back=rows(home/'第一阶段交付_20261217/月度背景.csv',records['月度背景.csv'])
    daily=measurement(home,'daily_local.csv','计算结果')
    require([r['date'] for r in daily]==sorted(set(r['date'] for r in daily)),'Date uniqueness')
    observed=[]
    prices=[]
    dates=[]
    for r in back:
        rows_m=[v for v in daily if v['date'][:7]==r['month'] and v['P']]
        values=np.array([float(x['P']) for x in rows_m])
        require(len(rows_m)==int(float(r['quote_days'])) and min(values)>0,'Count and positivity')
        gap=float(values.mean()-float(r['monthly_spot']))
        require(abs(gap)<1.e-6,'Monthly mean')
        observed.append(dict(month=r['month'],quotes=len(values),first=rows_m[0]['date'],last=rows_m[-1]['date'],
                             discrepancy=gap,mean=values.mean(),low=values.min(),high=values.max()))
        if r['month'] in panel_dates:
            prices.append(values)
            dates.append(np.array([int(x['date'][-2:]) for x in rows_m]))
    require(len(prices)==35 and [r['month'] for r in observed[-35:]]==panel_dates,'Joint dates')
    cpi=np.array([float(x['cpi']) for x in panel])
    forecasts={'national':np.diff(np.log([float(r['book_t']) for r in panel])),
               'alternate':np.diff(np.log([float(r['case_t']) for r in panel])),
               'first':np.log1p(np.array([float(r['first_mom_pct']) for r in panel][1:])/100)}
    blocks=[np.convolve(x,np.ones(5)/5,mode='valid') for x in prices]
    fixed=dict(month=np.array([p.mean() for p in prices]),
               first=np.array([p[0] for p in prices]),last=np.array([p[-1] for p in prices]),
               first5=np.array([p[0] for p in blocks]),last5=np.array([p[-1] for p in blocks]),
               middle5=np.array([p[(len(p)-1)//2] for p in blocks]))
    columns=[]
    cases=[]
    table=[]
    scheduled=[]
    for key,q in forecasts.items():
        u=coefficients(q)
        close(u.sum(),0.,1.e-12)
        def stats(name,value):
            p=np.log(value/cpi)
            return dict(mode=key,weight=name,slope=float(p@u),corr=float(np.corrcoef(np.diff(p),q)[0,1]))
        for name,x in fixed.items():
            table.append(stats(name,x))
        for j in range(1,32):
            scheduled.append(stats(j,by_day(dates,prices,j)))
        for series,h in [(prices,1),(blocks,5)]:
            r,path=examine(series,cpi,q,key,h)
            cases.append(r)
            columns.extend(path)
    x=source.validate(read(source.OUT))
    close(x['more'][0]['observed'],table[0]['slope'],1.e-9)
    selected=[r['slope'] for r in scheduled if r['mode']=='national']
    metrics=dict(cases=cases,measures=table,clock=[min(selected),max(selected)],
                   n=len(daily),nonempty=sum(r['quotes'] for r in observed),
                   max_gap=max(abs(r['discrepancy']) for r in observed),
                   same_month_bound=x['more'][0]['upper'])
    return metrics,{'daily_check.csv':observed,'common.csv':columns,'schedules.csv':scheduled,
                    'fixed.csv':table,'intervals.csv':cases}


def validate(r):
    check_hashes(r,FILES)
    m=r['summary']
    require(r['design']==PLAN and m['n']==1397 and m['nonempty']==1396 and
            len(m['cases'])==6 and len(m['measures'])==18 and m['max_gap']<1.e-6,'Availability')
    for t in m['cases']:
        require(t['lo_independent']<=t['lo_mixture']<=t['lo_common']+1.e-10 and
                t['hi_common']-1.e-10<=t['hi_mixture']<=t['hi_independent'],'Envelopes')
    return m


def run(base,out):
    sig=fingerprints(FILES)
    m,t=compute(base)
    rec=dict(summary=m,design=PLAN,sha256_lf=sig)
    validate(rec)
    return finish(private_directory(out),rec,t)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.out),'Use both paths')
    r=run(x.base,x.out) if x.base else read(OUT)
    print(validate(r)['cases'])
