"""#887. Real household bond prices and nominal one-month CCDC curve scale."""
import argparse
import json
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from . import (dispatch_commit_resources as resource, dispatch_industry_curve_move as move,
               live_rent_data as data)
from .record import ROOT, VERIFY, digest, read, rows, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_bond_scale_20261229.json'
PUBLIC = VERIFY/REG.name
FIN = VERIFY/'lc_evidence_dispatch_industry_futures_20261229.json'
FILES = list(dict.fromkeys([*resource.FILES,move.PUBLIC,FIN,data.NBS,data.audit('rates'),
                            REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_bond_scale.py']))
CLOCK = timezone(timedelta(hours=8))
RULES = ('simple_month','actual_365','continuous_month')


def code():
    require(read(REG)['id']==887,'Bond scale registration')
    data.match(data.audit('rates'),data.NBS)
    return move.issue.basis.canonical(fingerprints(FILES))


def deposit(y_pct,days):
    rate = y_pct/100.
    require(np.isfinite(rate) and rate>-1. and 0<days<60,'Finite annual percent and month gap')
    return np.array([1./(1.+rate/12.),1./(1.+days*rate/365.),np.exp(-rate/12.)])


def implied(real,nominal):
    require(np.isfinite(real).all() and np.isfinite(nominal).all() and min(np.min(real),
            np.min(nominal))>0.,'Positive bond prices')
    return 100.*(real/nominal-1.)


def point_series(raw):
    require(len(raw)==1 and raw[0]['ycDefName']=='中债国债收益率曲线(即期)' and
            raw[0]['ycDefId']=='2c9081e50a2f9606010a3068cae700010.083333','CNY one-month spot')
    by_day = {}
    for stamp,y in raw[0]['seriesData']:
        d = datetime.fromtimestamp(stamp/1000.,CLOCK)
        key = d.date().isoformat()
        require(d.time()==datetime.min.time() and key not in by_day and np.isfinite(y),'Daily node')
        by_day[key] = y
    return by_day


def opening(t):
    d = date.fromisoformat(t+'-01')+timedelta(days=32)
    return d.isoformat()[:7]


def market(lab,ed):
    raw = lab/'夜间_20261229'/'债券外核'/'原始核读.json'
    require(digest(raw)==read(REG)['sha256'],'Signed curve')
    rates = point_series(read(raw))
    fin = lab/'行业检验_20261229'/f'finance{ed}.json'
    require(digest(fin)==read(FIN)['private'],'Same D10 dates')
    days = {z['month']:z['day'] for z in read(fin)['levels']['10']}
    months = move.DATES
    require(len(months)==22 and tuple(t for t in months if opening(t) in months)==resource.DAYS
            and len(rates)==453 and all(days[t] in rates for t in (*months,'2025-04')),
            'All 23 D10 with original scoring gap')
    cpi = {v['month']:v for v in rows(data.NBS) if v['measure']=='mom' and v['series']=='CPI'}
    out = {}
    for t in resource.DAYS:
        next_t = opening(t)
        start,end = days[t],days[next_t]
        now,after = cpi[t],cpi[next_t]
        for label,v in ((start,now),(end,after)):
            require(v['release_date']>label and
                    digest(data.NBS.parent/v['raw_file'])==v['raw_sha256'],'Later CPI releases')
        gap = (date.fromisoformat(end)-date.fromisoformat(start)).days
        out[t] = (start,end,gap,deposit(rates[start],gap),float(after['rate_pct']))
    return out

def cohort(plan,lo,hi):
    require(len(plan)==20 and lo<hi and all(np.isfinite(p).all() and
            p.shape in ((8,8),(64,8)) for p in plan),'Complete matched cohort')
    shares = np.array([[(p<lo).sum(),(p>hi).sum(),((p>=lo)&(p<=hi)).sum()] for p in plan])
    weights = shares/shares.sum(1)[:,None]
    counts = shares.sum(0)
    return dict(low=int(counts[0]),high=int(counts[1]),inside=int(counts[2]),
                all_low=int((weights[:,0]==1).sum()),all_high=int((weights[:,1]==1).sum()),
                any_inside=int((weights[:,2]>0).sum()),all_inside=int((weights[:,2]==1).sum()),
                all_outside=int((weights[:,2]==0).sum()),equal=weights.mean(0).tolist(),
                quantiles=np.quantile(np.concatenate(plan),[0.,.25,.5,.75,1.]).tolist())


def save(path,val):
    if not path.exists():
        with path.open('x',encoding='utf8') as f:
            json.dump(val,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n')
    require(read(path)==val,'Exact saved output')


def compute(lab,ed):
    signature = code()
    obs = market(lab,ed)
    rates = np.array([v[-1] for v in obs.values()])
    lo,hi = float(min(rates)-.05),float(max(rates)+.05)
    results = {}
    peak = 0.
    prices = []
    for t,r in resource.load(lab,ed):
        q = r['bond1']
        m = (r['beta'][:,None,None]*
             (r['cons1'][:,:,None,0]/r['cons2'][:,:,:,0])**r['gamma'][:,None,None,0])
        error = max(abs(m-r['M2'][:,:,:,0]).max(),abs(q-(m*r['prob2']).sum(-1)).max())
        expected = 64 if t=='2026-03' else 8
        require(q.shape==(expected,8) and not r['terminal1'].any() and error<=1.e-8,
                'Worker kernel and nonterminal first month')
        peak = max(peak,float(error))
        start,end,gap,qN,cpi = obs[t]
        prices.append(q)
        results[t] = dict(start=start,end=end,gap=gap,cpi=cpi,qN=qN.tolist(),
                          q=q.tolist(),implied=implied(q[None,:,:],qN[:,None,None]).tolist(),
                          leaves=int(r['terminal2'].sum()))
    require(len(results)==20 and signature==code(),'Complete and unchanged')
    output = lab/'夜间_20261229'/'债券外核'/f'scale887{ed}.json'
    save(output,results)
    series = [np.asarray(v['implied']) for v in results.values()]
    label = [z['gap'] for z in results.values()]
    require((min(label),max(label))==(23,40),'Quote interval')
    return dict(id=887,code=signature,private=digest(output),dates=23,windows=len(results),
                peak=peak,cpi=[lo,hi],nominal=[min(z['qN'][0] for z in results.values()),
                                             max(z['qN'][0] for z in results.values())],
                q=np.quantile(np.concatenate(prices),[0.,.25,.5,.75,1.]).tolist(),
                leaves=sum(z['leaves'] for z in results.values()),
                terms={k:cohort([v[j] for v in series],lo,hi) for j,k in enumerate(RULES)})

def verify(x):
    require(x['id']==887 and x['code']==code() and x['dates']==23 and x['windows']==20 and
            x['peak']<=1.e-8 and len(bytes.fromhex(x['private']))==32 and
            set(x['terms'])==set(RULES) and min(x['q'])>0.,'Bond inputs')
    for z in x['terms'].values():
        require(z['low']+z['inside']+z['high']==1728 and z['all_outside']+z['any_inside']==20
                and abs(sum(z['equal'])-1.)<1.e-12
                and z['all_low']+z['all_high']<=z['all_outside'] and
                0<=z['all_inside']<=z['any_inside'] and sorted(z['quantiles'])==z['quantiles'],
                'All addresses, no interpolation')
    return x['terms']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Publish only signed double replay')
    if a.lab:
        require(not a.lab.is_relative_to(ROOT),'Private outside repository')
        x = compute(a.lab,'A')
        require(x==compute(a.lab,'B'),'Identical D and date clocks')
        print(verify(x))
        if a.publish:
            save(PUBLIC,x)
    else:
        print(verify(read(PUBLIC)))
