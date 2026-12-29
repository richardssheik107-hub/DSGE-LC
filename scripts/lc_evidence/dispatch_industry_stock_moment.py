"""#874. Physical stock definitions and one-path covariance bounds. No new model."""
import argparse
from calendar import monthrange
from itertools import combinations
from pathlib import Path

import numpy as np

from . import (dispatch_industry_stock_balance as stock, dispatch_industry_spot_leg as spot,
               dispatch_industry_reach as reach)
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_stock_moment_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*stock.FILES,*stock.PUBLIC,*spot.FILES,spot.PUBLIC,*reach.FILES,reach.PUBLIC,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_stock_moment.py']))
c = spot.c
Y = ('plant','refinery','downstream','subtotal','refinery_share','per_day_output','days')
X = ('spot','close_common','settle_common','close_premium_move','settle_premium_move')


def signature():
    require(read(REG)['id']==874,'Scope')
    return stock.basis.canonical(fingerprints(FILES))


def covariance(x,y):
    a,b = np.asarray(x),np.asarray(y)
    return float((a-a.mean())@(b-b.mean())/len(a))


def maximum(blocks,dates,k=8):
    """Enclose the maximum with two analytic upper bounds and feasible words."""
    n = len(dates)
    ax,ay = np.mean([v.mean(0) for v in blocks],axis=0)
    x,y = zip(*[(v-[ax,ay]).T for v in blocks],strict=True)
    candidates = []
    def best(obj):
        peak,idx = reach.calendar_max(obj,dates,k)
        candidates.append(covariance(*np.array([v[j] for j,v in zip(idx,blocks,strict=True)]).T))
        return peak/n
    plus = best([(a+b)**2 for a,b in zip(x,y,strict=True)])/4.
    prod = best([a*b for a,b in zip(x,y,strict=True)])
    left,right = [(-best([-t for t in group]),best(group)) for group in (x,y)]
    correction = max(abs(a*b) for a in left for b in right)
    upper = min(plus,prod+correction)
    require(upper+1.e-12>=max(candidates),'Witness does not exceed either upper bound')
    return dict(plus=float(plus),product=float(prod+correction),upper=float(upper),witness=max(candidates))


def extremes(x,y,count):
    values = []
    for skip in combinations(range(len(y)),count):
        mask = np.ones(len(y),bool)
        mask[list(skip)] = False
        values.append(covariance(x[mask],y[mask]))
    return [len(values),sum(v>0 for v in values),min(values),max(values)]


def price_stock(x,y):
    require(x.shape==(len(y),len(X)) and y.shape[1]==len(Y) and len(y)>=3,'Complete matched data')
    c._same(y[:,1],y[:,3]+y[:,4],'Refinery factorization')
    c._same(y[:,0],y[:,5]+y[:,6],'Plant coverage')
    result = {}
    for key,u in zip(X,x.T,strict=True):
        parts = np.array([covariance(u,v) for v in y.T])
        c._same(parts[1],parts[3]+parts[4],'Refinery covariance identity')
        c._same(parts[0],parts[5]+parts[6],'Days identity')
        result[key] = dict(covariance=parts.tolist(),omit_one=[extremes(u,v,1) for v in y.T],
                           omit_two=[extremes(u,v,2) for v in y.T])
    return dict(n=len(y),values=result)


def report(blocks,dates):
    require(len(blocks)==len(dates)>1,'One panel per target date')
    out = {}
    for key,index in [('spot',0),('common',2),('premium_move',1)]:
        mats = [z[:,[index,4]] for z in blocks]
        out[key] = dict(expected=c.shared.exact(mats,dates),**maximum(mats,dates))
    c._same(out['spot']['expected']+out['premium_move']['expected'],out['common']['expected'],
            'Same linked draws for all model coordinates')
    return out


def length(d):
    return monthrange(*map(int,d.split('-')))[1]


def compute(lab,ed):
    code = signature()
    s = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    p = stock.basis.folder(lab)/f'history{ed}.json'
    source = read(spot.PUBLIC)
    spot.verify(source)
    stock.verify([read(q) for q in stock.PUBLIC])
    require(digest(s)==source['private'] and digest(p)==read(stock.PUBLIC[0])['private'],'Frozen input pair')
    history = read(p)
    view = {}
    archive = read(s)
    require(tuple(archive)==c.DATES,'Original calendar order')
    for version in stock.history.VERSIONS:
        series = history['series'][version]
        links = {r['right']:r for r in history['pairs'][version]}
        result = {}
        def two(d):
            row = series[d]
            a,b = float(row['refinery_t']),float(row['downstream_t'])
            require(a>0 and b>0,'Positive stocks')
            return np.log([a,b,a+b,a/(a+b)])
        for d,w in archive.items():
            prior = links[d]['left']
            require(c.strip_shift(prior)==d,'True previous month')
            p1,p2 = (spot.columns(np.array(w['actual'][i])) for i in spot.MARKS)
            c._same(p1[[0,3,4]],p2[[0,3,4]],'Same real spot and quantities')
            qday = p1[3]-np.log(length(d)/length(prior))
            x = [p1[0],p1[2],p2[2],p1[1],p2[1]]
            y = [p1[4],*(two(d)-two(prior)),qday,p1[4]-qday]
            result[d] = (x,y,links[d]['same_print'])
        view[version] = result
    a,b = view.values()
    require(a==b,'2023 revisions cannot change the endpoint window')
    out = {}
    for key,days in c.WINDOWS.items():
        linked = [c._calendar_date(d) for d in days]
        rows = [spot.columns(archive[d]['model']) for d in days]
        q = report(rows,linked)
        x,y = [np.array([a[d][j] for d in days]) for j in range(2)]
        mask = np.array([a[d][2] for d in days],bool)
        actual = price_stock(x,y)
        for k,m in [('spot','spot'),('close_common','common'),('settle_common','common')]:
            value = actual['values'][k]['covariance'][0]
            actual['values'][k]['above_upper'] = bool(value>q[m]['upper']+1.e-10)
        out[key] = dict(data=actual,same_n=int(mask.sum()),
                        same=price_stock(x[mask],y[mask]) if mask.sum()>=3 else None,model=q)
    return dict(id=874,code=code,prior=digest(spot.PUBLIC),stocks=list(Y),windows=out)


def verify(r):
    require(r['id']==874 and r['code']==signature() and r['prior']==digest(spot.PUBLIC)
            and r['stocks']==list(Y) and r['windows'].keys()==c.WINDOWS.keys(),'Frozen receipt')
    for k,w in r['windows'].items():
        n = len(c.WINDOWS[k])
        require(w['data']['n']==n and 0<=w['same_n']<=n and
                ((w['same'] is None and w['same_n']<3) or w['same']['n']==w['same_n']),'Counts')
        for body in (w['data'],w['same']):
            if not body:
                continue
            count = body['n']
            for u in body['values'].values():
                a = u['covariance']
                c._same(a[1],a[3]+a[4],'Location and total')
                c._same(a[0],a[5]+a[6],'Scale and days')
                for name,num in [('omit_one',count),('omit_two',count*(count-1)//2)]:
                    require(len(u[name])==len(Y) and all(z[0]==num and 0<=z[1]<=num and z[2]<=z[3]
                            for z in u[name]),'All omissions retained')
        for name in w['model'].values():
            require(name['upper']==min(name['plus'],name['product'])
                    and max(name['witness'],name['expected'])<=name['upper']+1.e-10,'Covariance enclosure')
    return r['windows']['all_22']['model']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(not a.publish or a.lab,'Private checks required')
    if a.lab:
        x,y = [compute(a.lab,ed) for ed in 'AB']
        require(x==y,'Same market series and model covariances')
    else:
        x = read(PUBLIC)
    print(verify(x))
    if a.publish:
        stock.basis.seal(PUBLIC,x)
