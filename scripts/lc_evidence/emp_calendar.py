"""One sparse research calendar, with non-interchangeable clocks and vintages."""
import argparse
import math
from pathlib import Path

import numpy as np

from . import emp_anchor as anchor
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,
                     mapped,months,private_directory,read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_emp_calendar_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = [DOC,anchor.DOC,Path(__file__).resolve()]
ROUTES = ('sc','mica','salt')
ORIG = ('spodumene','lepidolite','brine')
COST = ('cost_spodumene_cny_t','cost_lepidolite_cny_t')
MONTHS = months('2020-01','2026-06')


def source(root,key):
    name,sha,start,end = PLAN['tables'][key]
    series = rows(root/name,sha)
    if key!='clocks':
        require([i['month'] for i in series]==months(start,end),key+' calendar')
    return series


def windows(astro):
    for k,period in PLAN['periods'].items():
        yield k,[astro[t] for t in months(*period)]


def positive(values):
    v = np.asarray(values,float)
    require(np.isfinite(v).all() and v.min()>0,'Positive observed quantity')
    return v


def fields(source_key,table):
    return [source_key+'_'+k for k in table[0] if k!='month']


def assemble(root):
    tables = {k:source(root,k) for k in ('inputs','routes','market')}
    sources = {key:mapped(z,'month') for key,z in tables.items()}
    data,prod,market = sources.values()
    clocks = source(root,'clocks')
    for rank in range(1,15):
        sub = [r for r in clocks if int(r['rank'])==rank]
        expected = 'extended' if rank<=10 else 'prior'
        require([r['month'] for r in sub]==months(*PLAN['periods'][expected]),'Quote clock')
        if rank==PLAN['quote_day']:
            require(sub==tables['market'],'Primary quote table')
    diffs = []
    for i,t in enumerate(prod):
        r = prod[t]
        q = int(r['primary_t'])
        require(q==sum(int(r[k+'_t']) for k in ROUTES),'Primary excluding recycling')
        positive([r[k+post] for k in ROUTES for post in ('_t','_pct')])
        if t in data:
            delta = [float(data[t]['lc_output_'+key+'_t'])-int(r[tag+'_t'])
                     for tag,key in zip(ROUTES,ORIG,strict=True)]
            if any(delta):
                diffs.append(t)
        if t in market:
            z = market[t]
            require(all(float(z[k])==int(r[k+'_t']) for k in (*ROUTES,'recycle'))
                    and float(z['q'])==q and z['day'][:7]==t,'Market and route coverage')
            for quote,field in [('close','basis'),('settle','basis_settle')]:
                require(abs(math.log(float(z[quote])/float(z['spot']))-float(z[field]))<1e-12,
                        'Same-day log ratio')
            if i>16:
                p = market[list(prod)[i-1]]
                for name,delta in [('q','dq'),('mysteel','di'),('spot','dp')]:
                    diff = math.log(float(z[name])/float(p[name]))
                    if delta=='dp':
                        diff -= math.log(float(z['cpi'])/float(p['cpi']))
                    require(abs(diff-float(z[delta]))<1e-12,'Growth '+name)
    require(diffs==['2024-06'],'Protect known vintage difference')
    first = months(*PLAN['periods']['calibration'])
    Q = np.array([[int(prod[t][k+'_t']) for k in ROUTES] for t in first])
    np.testing.assert_allclose(Q.sum(0)/Q.sum(),anchor.PLAN['shares'],atol=2e-15,rtol=0)
    for field in COST:
        require([t for t,row in data.items() if row[field]]==months('2022-11','2025-09'),
                'Cost proxy window')
    calendar = []
    for t in MONTHS:
        r = dict(month=t)
        for key,d in sources.items():
            r['has_'+key] = int(t in d)
            r.update({key+'_'+col:d.get(t,{}).get(col,'') for col in tables[key][0] if col!='month'})
        r['has_cost'] = int(all(data.get(t,{}).get(k,'') for k in COST))
        r['vintage_gap'] = int(t in diffs)
        r['role'] = ('background' if t<first[0] else 'weight' if t<=first[-1]
                     else 'historical' if t<='2026-02' else 'review')
        calendar.append(r)
    sets = {k:{r['month'] for r in calendar if r['has_'+k]}
            for k in ('inputs','routes','market','cost')}
    counts = {k:len(v) for k,v in sets.items()}
    joint = set.intersection(*sets.values())
    require(joint==set(months('2024-05','2025-09')),'Full calendar overlap')
    # Strict comparability excludes levels from the conflicting production
    # vintage. This diagnostic never changes the main market window.
    strict = joint.difference(diffs)
    pairs = lambda u:sum(a in u and b in u for a,b in zip(MONTHS,MONTHS[1:]))
    info = dict(plan=PLAN,sha256_lf=fingerprints(FILES),observed=counts,union=len(calendar),
                joint=len(joint),joint_pairs=pairs(joint),aligned=len(strict),
                aligned_pairs=pairs(strict),different_route_tonnes=diffs,
                origin=anchor.PLAN['source_sha256'],shares=anchor.PLAN['shares'],
                quote_records=len(clocks),provenance='Historical vintages. Same month is not same release.')
    return info,calendar


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['shares']==anchor.PLAN['shares']
            and v['origin']==anchor.PLAN['source_sha256']
            and v['observed']==dict(inputs=69,routes=42,market=26,cost=35)
            and [v[k] for k in ('union','joint','joint_pairs','aligned','aligned_pairs','quote_records')]
            ==[78,17,16,16,14,348] and v['different_route_tonnes']==['2024-06']
            and len(v['local_sha256']['calendar.csv'])==64,'Calendar')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    info,calendar = assemble(a.root)
    result = validate(finish(private_directory(a.out),info,{'calendar.csv':calendar}))
    if a.publish:
        write_json(OUT,result)
    else:
        require(result==read(OUT),'Independent rebuild')
    print(result['observed'],result['joint'],result['aligned_pairs'])

