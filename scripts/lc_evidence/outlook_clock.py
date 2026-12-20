"""Avoid using future dates to construct pre-survey prices, and separate the event gap."""
import argparse
from pathlib import Path

import numpy as np

from . import outlook as prior
from .record import (HERE,VERIFY,check_hashes,close,digest,finish,fingerprints,measurement,
                     private_directory,read,require,rows,write_json)


SPEC = HERE/'outlook_clock_scope.json'
PLAN = read(SPEC)
FILES = [*prior.FILES,prior.OUT,SPEC,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_outlook_clock_20261220.json'
LEGS = ('pre','bridge','post','combined')


def price_windows(previous,pairs,date,k=0):
    require(previous>0 and [d for d,v in pairs]==sorted({d for d,v in pairs}) and min(v for d,v in pairs)>0
            and k>=0,'Ordered prices')
    left = [price for t,price in pairs if t<date]
    right = [price for t,price in pairs if t>date]
    if len(left)<=k or len(right)<=k:
        return None
    a,b = (left[-1-k],right[k]) if k else (previous,right[-1])
    legs = [np.log(left[-1]/a),np.log(right[0]/left[-1]),np.log(b/right[0])]
    close(sum(legs),np.log(b/a),1e-12)
    return dict(pre=float(legs[0]),bridge=float(legs[1]),post=float(legs[2]),combined=float(np.log(b/a)),
                start=left[-1],end=right[0],npre=len(left),npost=len(right))


def profile(d):
    def col(k):
        return np.array([r[k] for r in d],float)
    def change(v):
        return np.log1p(v/100)
    def center(x):
        return x-x.mean()
    def rho(x,y):
        a,b = center(x),center(y)
        require(np.linalg.norm(a)*np.linalg.norm(b)>0,'Variation')
        return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    y = change(col('actual_pct'))
    f = change((col('low')+col('high'))*.5)
    q = col('book')
    diff = y-f
    lo = change(col('actual_pct')-col('half_pp'))-change(col('high')+col('forecast_half_pp'))
    hi = change(col('actual_pct')+col('half_pp'))-change(col('low')-col('forecast_half_pp'))
    result = {}
    scale = np.linalg.norm(center(col('combined')))*np.linalg.norm(center(y))
    for leg in LEGS:
        x = col(leg)
        c = center(x)/scale
        exposure = float(c@diff)
        result[leg] = dict(actual=rho(x,y),forecast=rho(x,f),news=rho(x,diff),revised=rho(x,q),
                           fscore=float(c@f),nscore=exposure,bounds=prior.linear_range(c,lo,hi))
    return result


def context(base,folder):
    evidence = read(prior.OUT)
    prior.validate(evidence)
    src = rows(folder/'clock.csv',evidence['local_sha256']['clock.csv'])
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    k = '产量版本.csv'
    actual = rows(home/'第一阶段交付_20261217'/k,read(prior.PHASE1)['local_sha256'][k])
    require([x['month'] for x in src]==[q['month'] for q in actual]==prior.DATES,'Levels')
    raw = measurement(home,'daily_local.csv','计算结果')
    daily = {}
    for z in raw:
        if z['P']:
            daily.setdefault(z['date'][:7],[]).append((z['date'],float(z['P'])))
    experiments = []
    comparison = []
    observations = []
    for h in [0,*PLAN['matched']]:
        table = []
        for i,r in enumerate(src):
            if r['split']!='True' or r['month'] not in prior.ACTIVE:
                continue
            d = r['reported'][:10]
            w = price_windows(daily[prior.target.DATES[33+i]][-1][1],daily[r['month']],d,h)
            if h==0:
                require(w is not None,'Original split')
            if w is None:
                continue
            require(d[:7]==r['month'] and r['release'][:7]>r['month'],'Information dates')
            table.append(dict(**r,**w,h=h))
            if not h:
                f = (float(r['low'])+float(r['high']))/2
                y = float(r['actual_pct'])
                comparison.append(dict(month=r['month'],survey=f,flat=0.,actual=y,
                                       previous=float(actual[i-1]['first_mom_pct']) if i else None))
        result = profile(table)
        leave = [profile(table[:i]+table[i+1:]) for i in range(len(table))]
        for leg in LEGS:
            result[leg]['leave'] = {k:[min(v[leg][k] for v in leave),max(v[leg][k] for v in leave)]
                                    for k in ('actual','forecast','news','revised')}
        experiments.append(dict(h=h,n=len(table),dates=[r['month'] for r in table],legs=result))
        observations.extend(table)
    return experiments,comparison,observations


def benchmark(rows):
    result = []
    for known in (False,True):
        subset = [row for row in rows if not known or row['previous'] is not None]
        actual = np.array([a['actual'] for a in subset])
        for key in (['survey','flat','previous'] if known else ['survey','flat']):
            x = np.array([r[key] for r in subset])
            e = x-actual
            result.append(dict(known=known,n=len(actual),key=key,mae=float(abs(e).mean()),
                               rms=float(np.sqrt((e@e)/len(actual))),bias=float(e.mean())))
    return result


def validate(r):
    check_hashes(r,FILES)
    src = prior.validate(read(prior.OUT))
    main = [q['month'] for q in src['sources'] if q['split'] and q['month'] in prior.ACTIVE]
    require([x['h'] for x in r['cases']]==[0,*PLAN['matched']] and r['cases'][0]['dates']==main,'Set')
    dates = main
    for c in r['cases']:
        require(c['dates']==sorted(set(c['dates'])) and c['n']==len(c['dates']) and
                set(c['dates']).issubset(dates) and set(c['legs'])==set(LEGS),'Coverage')
        dates = c['dates']
        for v in c['legs'].values():
            require(v['bounds'][0]-1e-12<=v['nscore']<=v['bounds'][1]+1e-12 and
                    all(-1<=v[k]<=1 and -1<=v['leave'][k][0]<=v['leave'][k][1]<=1
                        for k in ('actual','forecast','news','revised')),'Ranges')
        for k in ('fscore','nscore'):
            close(sum(c['legs'][leg][k] for leg in LEGS[:-1]),c['legs']['combined'][k],1e-10)
        z = c['legs']['combined']
        close(z['fscore']+z['nscore'],z['actual'],1e-10)
    require([(t['key'],t['n']) for t in r['errors']]==[('survey',25),('flat',25),
            ('survey',24),('flat',24),('previous',24)] and
            all(t['rms']>=t['mae']>=abs(t['bias'])-1e-12 for t in r['errors']),'Forecast loss')
    return r


def run(base,folder,out):
    sig = fingerprints(FILES)
    cases,comparison,obs = context(base,folder)
    record = validate(dict(sha256_lf=sig,cases=cases,errors=benchmark(comparison)))
    return finish(private_directory(out),record,{'returns.csv':obs,'comparison.csv':comparison})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','folder','out'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--publish',action='store_true')
    opts = vars(parser.parse_args())
    publish = opts.pop('publish')
    if any(opts.values()):
        require(all(opts.values()),'Missing inputs')
        v = run(**opts)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Original inputs required')
        v = validate(read(OUT))
    print([a['n'] for a in v['cases']])
