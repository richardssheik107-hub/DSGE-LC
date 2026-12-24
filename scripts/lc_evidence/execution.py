"""Dated output plans and prior factory inventories. Fixed levels, timing and deletion diagnostics."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import (forecast_extension as fe, plan_error as pe, quote_clock_check as qc,
               survey_followup as sf, survey_extension as se)
from .record import (ROOT,VERIFY,check_hashes,close,fingerprints,finish,mapped,months,private_directory,
                     read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_execution_plan_20261225.json'
OUT = VERIFY/'lc_evidence_execution_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*[p for m in (fe,pe,qc,sf,se) for p in [*m.FILES,m.OUT]],DOC,
                            Path(__file__).resolve()]))
EARLY = months(*PLAN['windows']['early'])
NEW = months(*PLAN['windows']['primary'])
QUOTES = ['close','settlement']


def load(base,night):
    def table(m,path):
        v = read(m.OUT)
        check_hashes(v,m.FILES)
        return rows(path,v['local_sha256'][path.name])
    old = mapped(pe.pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    add = mapped(table(fe,night/'排产延续A/核验/monthly.csv'),'month')
    for d in ('2025-08','2025-09'):
        for k in ('actual_t','planned_t','prior_t'):
            close(float(old[d][k]),float(add[d][k]))
    production = {**old,**add}
    stocks = mapped(table(se,night/'调查扩展A/月度/articles.csv'),'month')
    stock_add = mapped(table(sf,night/'调查延续A/月度/late.csv'),'month')
    # The HTML wrappers changed between captures. Section 251 checks both original files.
    history = sf.validate(read(sf.OUT))
    anchor = '2026-02'
    require(stocks[anchor]['sha256']==history['previous_sha256'] and
            all(stocks[anchor][k]==stock_add[anchor][k] for k in
                ('month','stock_mysteel','published','source_url')),'Overlap')
    stocks.update(stock_add)
    prices = table(qc,night/'报价时点E/links.csv')
    clocks = {q:mapped([a for a in prices if a['kind']=='rank' and a['key']=='10' and
                         a['quote']==q],'month') for q in QUOTES}
    result = []
    for t in EARLY+NEW:
        u = pe.lag(t)
        w = pe.lag(u)
        r = production[t]
        a,f,b = [float(r[k]) for k in ('actual_t','planned_t','prior_t')]
        da,df = [float(r[k]) for k in ('actual_half_t','plan_half_t')]
        db = float(production[u]['actual_half_t'])
        close(b,float(production[u]['actual_t']))
        require(r['plan_reported']<r['reported'] and min(a-da,f-df,b-db)>0.,'Dates and scale')
        i,j = [float(stocks[m]['stock_mysteel']) for m in (u,w)]
        time = max(stocks[m]['published'] for m in (u,w))
        stamp = r['plan_reported']
        item = dict(month=t,inventory_release=time,plan_release=stamp,actual_release=r['reported'],
                    stock_earlier=time<stamp,tied=time==stamp,plan_premonth=stamp[:7]<t,
                    x=i/j-1.,y=a/b-1.,f=f/b-1.,miss=(a-f)/b,
                    xlo=(i-.5)/(j+.5)-1.,xhi=(i+.5)/(j-.5)-1.,
                    days=monthrange(*map(int,t.split('-')))[1]-monthrange(*map(int,u.split('-')))[1])
        bounds = [(a-f+sign*(da+df))/(b+side*db) for sign in (-1,1) for side in (-1,1)]
        item.update(elo=min(bounds),ehi=max(bounds))
        for q in QUOTES:
            d = clocks[q][u]
            require(d['current'][:7]==u and d['current']<stamp[:10],'Quote not available')
            item[q+'_date'] = d['current']
            item[q+'_basis'] = float(d['future'])-float(d['spot'])
            value = float(d['spot'])-float(d['old_spot'])-float(d['inflation'])
            if 'price' in item:
                close(item['price'],value)
            item['price'] = value
        result.append(item)
    return result


def vector(items,k):
    return np.array([r[k] for r in items])


def score(items,controls=()):
    X = np.stack([np.ones(len(items)),*[vector(items,k) for k in controls]],1)
    y = np.stack([vector(items,k) for k in ('x','y','f','miss')],1)
    np.testing.assert_allclose(y[:,1],y[:,2]+y[:,3],atol=1.e-14,rtol=0.)
    if np.linalg.matrix_rank(X)<len(controls)+1:
        return None
    x,q,f,e = (y-X@np.linalg.lstsq(X,y,rcond=None)[0]).T
    den = np.linalg.norm(x)*np.linalg.norm(q)
    if min(den,np.linalg.norm(x)*np.linalg.norm(e))<1.e-14:
        return None
    result = dict(n=len(items),plan=float(x@f/den),miss=float(x@e/den),total=float(x@q/den),
                  corr=float(x@e/(np.linalg.norm(x)*np.linalg.norm(e))))
    close(result['plan']+result['miss'],result['total'],1.e-12)
    return result


def enclosure(items):
    # Pairwise covariance identity. Bound all ratios before summing the intervals.
    i,j = np.triu_indices(len(items),1)
    def bounds(k):
        lo,hi = [vector(items,k+suffix) for suffix in ('lo','hi')]
        return lo[i]-hi[j],hi[i]-lo[j]
    products = np.stack([a*b for a in bounds('x') for b in bounds('e')])
    z = [float(f(products,axis=0).sum()/len(items)**2) for f in (np.min,np.max)]
    require(z[0]<=np.cov(vector(items,'x'),vector(items,'miss'),ddof=0)[0,1]<=z[1],'Enclosure')
    return z


def profile(items):
    raw = score(items)
    require(raw is not None,'Degenerate observed series')
    report = dict(raw=raw,prior=sum(r['stock_earlier'] for r in items),
                  tie=sum(r['tied'] for r in items),premonth=sum(r['plan_premonth'] for r in items))
    if len(items)<8:
        return report
    spread = {}
    for width in (1,3):
        values = []
        for k in range(1-width,len(items)):
            keep = [a for j,a in enumerate(items) if not k<=j<k+width]
            values.append(score(keep)['miss'])
        spread[str(width)] = [len(values),min(values),max(values)]
    controls = {'days':['days'],**{q:['price',q+'_basis'] for q in QUOTES}}
    z = enclosure(items)
    report.update(omit=spread,covariance=z,controls={k:score(items,v) for k,v in controls.items()},
                  negative=raw['miss']<0 and z[1]<0 and all(a[2]<0 for a in spread.values()))
    return report


def analyze(data):
    require([r['month'] for r in data]==EARLY+NEW,'Full dates')
    splits = dict(early=EARLY,primary=NEW,
                  **{u:months(u,v) for u,v in PLAN['windows']['breaks']})
    return {k:profile([a for a in data if a['month'] in d]) for k,d in splits.items()}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['panels'])==['early','primary','2025-09','2026-03'],'Protocol')
    for p,n in zip(v['panels'].values(),(14,10,6,4),strict=True):
        r = p['raw']
        require(r['n']==n and ('controls' in p)==(n>=8) and p['tie']+p['prior']<=n,'Timing')
        close(r['plan']+r['miss'],r['total'],1.e-12)
        if n>=8:
            require(p['omit']['1'][0]==n and p['omit']['3'][0]==n+2 and
                    p['negative']==(r['miss']<0 and p['covariance'][1]<0 and
                                    all(u[2]<0 for u in p['omit'].values())),'Full sensitivity')
    return v


def run(base,night,out):
    private_directory(out)
    data = load(base,night)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),panels=analyze(data)))
    return finish(out,v,{'history.csv':data})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','night','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.out)
    for k,d in v['panels'].items():
        print(k,d)
    if a.publish:
        write_json(OUT,v)
