"""Two dates per price move, including previous-month carry and nontrading publication dates."""
import argparse
from pathlib import Path

import numpy as np

from . import outlook_clock as clock
from .record import (HERE,VERIFY,check_hashes,close,digest,finish,fingerprints,measurement,private_directory,
                     read,require,rows,write_json)

SPEC = HERE/'outlook_endpoints_scope.json'
OUT = VERIFY/'lc_evidence_outlook_endpoints_20261220.json'
FILES = [*clock.FILES,clock.OUT,SPEC,Path(__file__).resolve()]
prior = clock.prior
LABELS = ('pre','bridge','post','deflator')


def endpoints(prev,now,stamp,cpi_term):
    sequence = prev+now
    require(prev and now and [d for d,p in sequence]==sorted({d for d,p in sequence})
            and min(p for d,p in sequence)>0,'Quote chronology')
    a,b = len(prev),len(now)
    prices = np.array([p for d,p in sequence])
    start,end = prices[:a].mean(),prices[a:].mean()
    change = (end-start)/start
    lm = start*change/np.log1p(change) if change else start
    weights = np.r_[np.arange(1,a)/a,np.arange(b,0,-1)/b]
    direct = np.diff(prices)*weights/lm
    groups = np.array([0 if y[0]<stamp else (2 if x[0]>stamp else 1) for x,y in zip(sequence,sequence[1:])])
    sums = np.bincount(groups,weights=direct,minlength=3)
    # Verify each component by reconstructing price levels from only the selected differences.
    for i in range(3):
        level = np.r_[0.,np.cumsum(np.diff(prices)*(groups==i))]
        close(float(sums[i]),float((level[a:].mean()-level[:a].mean())/lm),1e-11)
    close(float(sums.sum()),float(np.log(end/start)),1e-11)
    return np.r_[sums,cpi_term]


def matrix(records,season=False):
    t = [r['month'] for r in records]
    def col(k):
        return np.array([r[k] for r in records],float)
    def growth(a):
        return np.log1p(a/100.)
    def resid(a):
        return prior.demean(t,a,season)
    z = resid(np.stack([v['exact'] for v in records]))
    x = resid(col('real'))
    y = resid(growth(col('actual_pct')))
    f = resid(growth(.5*(col('low')+col('high'))))
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    require(np.max(abs(x-z.sum(axis=1)))<1e-10 and norm>0,'Time split')
    table = z.T@np.column_stack([f,y-f])/norm
    lo = growth(col('actual_pct')-col('half_pp'))-growth(col('high')+col('forecast_half_pp'))
    hi = growth(col('actual_pct')+col('half_pp'))-growth(col('low')-col('forecast_half_pp'))
    return dict(n=len(t),cells=table.tolist(),bounds=prior.linear_range(z[:,2]/norm,lo,hi))


def validate(v):
    check_hashes(v,FILES)
    stats = prior.validate(read(prior.OUT))['stats']
    first = clock.validate(read(clock.OUT))
    require(list(v['panels'])==['all','split','calendar'] and [m['k'] for m in v['matched']]==list(range(5)),
            'Registered panels')
    for k,r in v['panels'].items():
        a = np.array(r['cells'])
        require(a.shape==(4,2) and np.isfinite(a).all() and r['n']==stats[k]['n'] and
                r['bounds'][0]-1e-10<=a[2,1]<=r['bounds'][1]+1e-10 and
                r['leave'][0]<=r['leave'][1],'Timing cells')
        for i,key in enumerate(('plan','news')):
            close(float(a[:,i].sum()),stats[k][key],1e-10)
    for g in v['matched']:
        require(g['n']==first['cases'][-1]['n'] and all(-1<=g[k]<=1 for k in ('actual','forecast','news')),
                'Fixed support')
    close(v['matched'][4]['news'],first['cases'][-1]['legs']['post']['news'],1e-11)
    require([(r['key'],r['n']) for r in v['errors']]==[('survey',25),('flat',25),('previous',25)],'Prior')
    for i in range(2):
        close(v['errors'][i]['mae'],first['errors'][i]['mae'],1e-11)
    return v


def run(base,folder,raw,out):
    from bs4 import BeautifulSoup
    sig = fingerprints(FILES)
    src = rows(folder/'clock.csv',read(prior.OUT)['local_sha256']['clock.csv'])[:29]
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    bydate = {}
    for r in measurement(home,'daily_local.csv','计算结果'):
        if r['P']:
            bydate.setdefault(r['date'][:7],[]).append((r['date'],float(r['P'])))
    for i,r in enumerate(src):
        r['exact'] = endpoints(bydate[prior.target.DATES[33+i]],bydate[r['month']],r['reported'][:10],
                               float(r['deflator']))
    panels = {}
    for key in ('all','split','calendar'):
        sample = [r for r in src if key!='split' or r['split']=='True']
        hit = matrix(sample,key=='calendar')
        loo = [matrix(sample[:i]+sample[i+1:],key=='calendar')['cells'][2][1] for i in range(len(sample))]
        panels[key] = dict(**hit,leave=[min(loo),max(loo)])
    cases,bench,obs = clock.context(base,folder)
    p = raw/'SMM2210.html'
    require(digest(p)==prior.PLAN['source_2210']['sha256'],'Base month')
    s = BeautifulSoup(p.read_bytes(),'lxml',from_encoding='utf8')
    t = [item.get_text(strip=True) for item in s.find_all('p')]
    phrase = t[t.index('碳酸锂')+1].split('。')[0]
    require('10月' in phrase and '碳酸锂产量' in phrase and bench[0]['previous'] is None,'Initial prior')
    bench[0]['previous'] = prior.rate(phrase)[0][0]
    errors = clock.benchmark(bench)[-3:]
    fixed = cases[-1]['dates']
    matches = []
    for k in range(5):
        data = []
        for i,r in enumerate(src):
            if r['month'] in fixed:
                a = clock.price_windows(bydate[prior.target.DATES[33+i]][-1][1],bydate[r['month']],r['reported'][:10],k)
                data.append(dict(**r,**a))
        q = clock.profile(data)['post']
        matches.append(dict(k=k,n=len(data),**{t:q[t] for t in ('actual','forecast','news')}))
    record = validate(dict(sha256_lf=sig,panels=panels,matched=matches,errors=errors))
    return finish(private_directory(out),record,{'comparison.csv':bench,
        'legs.csv':[dict(month=r['month'],**dict(zip(LABELS,r['exact'],strict=True))) for r in src]})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','folder','raw','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    opt = vars(p.parse_args())
    publish = opt.pop('publish')
    if any(opt.values()):
        require(all(opt.values()),'Original inputs')
        v = run(**opt)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Full run required')
        v = validate(read(OUT))
    print([z['n'] for z in v['panels'].values()])
