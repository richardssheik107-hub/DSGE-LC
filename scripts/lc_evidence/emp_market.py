"""A dated 22 + 4 panel, with no price-, sign- or model-based selection of reports."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_market_data as src
from .record import (check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

PLAN, OUT = src.PLAN, src.OUT
FILES = [*src.FILES, Path(__file__).resolve()]
FIELDS = list(PLAN['timing'])
QUOTES = dict(close='basis', settle='basis_settle')


def correlation(x, b, controls=()):
    """Residual correlations with an intercept. Reject collinear or degenerate comparisons."""
    n = len(x)
    require(n >= (PLAN['min_partial'] if len(controls) else 3), 'Too few observations')
    X = np.column_stack([np.ones(n), *controls])
    y = np.column_stack([x, b])
    require(np.isfinite(X).all() and np.isfinite(y).all() and
            np.linalg.matrix_rank(X) == X.shape[1], 'Invalid controls')
    require(all(np.linalg.matrix_rank(np.column_stack([X,z]))==X.shape[1]+1 for z in y.T),
            'Controls span a study variable')
    u = np.linalg.qr(X, mode='reduced')[0]
    a, c = (y-u@(u.T@y)).T
    den = np.linalg.norm(a)*np.linalg.norm(c)
    require(den > 1.e-14, 'No residual variation')
    return float(a@c/den)


def estimate(table, which, field, quote, label, drop=''):
    def vector(key):
        return [table[i][key] for i in which]
    b = vector(QUOTES[quote])
    x = [table[i+1]['di'] for i in which] if field == 'lead_di' else vector(field)
    r = dict(block=label, rank=table[0]['rank'], quote=quote, stock=field, omit=drop,
             n=len(b), simple=correlation(x,b), nominal='', expost='')
    if label != 'followup':
        r['nominal'] = correlation(x,b,[vector('dp_nominal')])
        r['expost'] = correlation(x,b,[vector('dp'),vector('dq')])
    return r


def dependencies(table, i, field):
    """Level dates in each precomputed observation. Never re-select a page after omitting a month."""
    t = table[i]['month']
    used = {table[i-1]['month'], t}
    if field == 'pre_day_change':
        used.update((table[i-1]['pre_day_month'],table[i]['pre_day_month']))
    else:
        u = {'di':t, 'lag_di':src.shift(t,-1), 'open_di':table[i]['open_month'],
             'pre_day_di':table[i]['pre_day_month']}[field]
        used.update((u,src.shift(u,-1)))
    return used


def evaluate(panel):
    allrows, omissions = [], []
    for table in panel.values():
        for field in FIELDS:
            supports = {i:dependencies(table,i,field) for i in range(1,22)}
            for q in QUOTES:
                allrows.append(estimate(table,range(1,22),field,q,'prior'))
                if len(table) == 26:
                    allrows.append(estimate(table,range(22,26),field,q,'followup'))
                for m in src.DATES[:22]:
                    ix = [i for i in supports if m not in supports[i]]
                    omissions.append(estimate(table,ix,field,q,'prior',m))
        for q in QUOTES:
            for f in ('di','lag_di','lead_di'):
                allrows.append(estimate(table,range(1,21),f,q,'lead_check'))
            for f in ('di','smm_di'):
                allrows.append(estimate(table,range(1,17),f,q,'source_check'))
    return allrows, omissions


def bounds(v):
    x = np.array(v)
    return [float(x.min()),float(x.max())]


def profile(data, omitted):
    summary = {}
    for r in data:
        key = (r['block'],r['stock'])
        summary.setdefault(key,[]).append(r)
    result = {}
    for (k,f), tab in summary.items():
        n = tab[0]['n']
        require(all(r['n']==n for r in tab), 'Unmatched lengths')
        out = dict(n=n,clocks=len(tab))
        for c in PLAN['controls']:
            if tab[0][c] == '':
                require(k=='followup' and c!='simple' and all(r[c]=='' for r in tab),
                        'No partial on four changes')
                continue
            main = [r[c] for r in tab if r['rank']==PLAN['primary']]
            require(len(main)==2, 'Same day close and settlement')
            out[c] = dict(close=main[0],settle=main[1],span=bounds([r[c] for r in tab]),
                          positive=sum(r[c]>0 for r in tab))
        if k=='prior':
            cut = [r for r in omitted if r['stock']==f]
            out['expost'].update(no7=bounds([r['expost'] for r in tab if r['rank']!=7]),
                                 omit=bounds([r['expost'] for r in cut]),
                                 omit10=bounds([r['expost'] for r in cut
                                                if r['rank']==PLAN['primary'] and r['quote']=='close']),
                                 sizes=[min(r['n'] for r in cut),max(r['n'] for r in cut)])
        result.setdefault(k,{})[f] = out
    return result


def chronology(table):
    blocks = {}
    for block in ('prior','followup'):
        rows = [r for r in table[1:] if r['block']==block]
        if not rows:
            continue
        def distance(t):
            return 12*int(t[:4])+int(t[5:])
        shift = [distance(r['pre_day_month'])-distance(prev['pre_day_month'])
                 for prev,r in zip(table,table[1:]) if r['block']==block]
        require(min(shift)>=0 and len(shift)==len(rows), 'Publication order')
        blocks[block] = dict(n=len(rows),current=sum(r['published'][:10] < r['day'] for r in rows),
                             lag=sum(r['lag_before_day'] for r in rows),
                             stale=shift.count(0),one=shift.count(1),multi=sum(v>1 for v in shift),
                             open_pre_same=sum(r['open_month']==r['pre_day_month'] for r in rows),
                             settle_flags=sum(not r['settle_in_range'] for r in rows),
                             link_flags=sum(not r['link_in_range'] for r in rows))
    return blocks


def validate(rec):
    check_hashes(rec,FILES)
    src.rf.validate(read(src.rf.OUT))
    require(rec['design']==PLAN and rec['units']==[26,348,380,3080] and
            list(rec['local_sha256']) == ['monthly.csv','clocks.csv','moments.csv','omissions.csv'] and
            all(len(h)==64 for h in rec['local_sha256'].values()), 'Source tables')
    s = rec['profile']
    sizes = {'prior':(21,28,FIELDS), 'followup':(4,20,FIELDS),
             'lead_check':(20,28,['di','lag_di','lead_di']), 'source_check':(16,28,['di','smm_di'])}
    require(s.keys()==sizes.keys() and list(rec['chronology'])==[str(r) for r in range(1,15)],'Studies')
    for k,(n,m,fields) in sizes.items():
        require(list(s[k])==fields, 'All definitions')
        for f in fields:
            r = s[k][f]
            require((r['n'],r['clocks'])==(n,m), 'Counts')
            for c in PLAN['controls']:
                if k=='followup' and c!='simple':
                    require(c not in r, 'No tail partial')
                    continue
                y = r[c]
                lo,hi = y['span']
                require(-1.<=lo<=min(y['close'],y['settle'])<=max(y['close'],y['settle'])<=hi<=1.
                        and 0<=y['positive']<=m, 'Rank range')
            if k=='prior':
                y = r['expost']
                require(y['span'][0]<=y['no7'][0]<=y['no7'][1]<=y['span'][1]
                        and -1.<=y['omit'][0]<=y['omit10'][0]<=y['omit10'][1]<=y['omit'][1]<=1.
                        and 6<=y['sizes'][0]<=y['sizes'][1]<21, 'Timing sensitivity')
    for rank, row in rec['chronology'].items():
        require(len(row)==1+int(int(rank)<=10),'Full dates')
        for k,r in row.items():
            require(r['current']==0 and r['n']==sizes[k][0]==r['stale']+r['one']+r['multi']
                    and 0<=r['lag']<=r['n'] and 0<=r['open_pre_same']<=r['n'], 'As-of')
    check = read(src.rm.OUT)['market']['full']['primary']
    close(s['prior']['di']['expost']['close'],check[2],1.e-12)
    close(s['prior']['di']['simple']['close'],check[5],1.e-12)
    close(s['followup']['di']['simple']['close'],
          read(src.rf.OUT)['summary']['followup']['primary'][5],1.e-12)
    return rec


def run(base,book,out):
    private_directory(out)
    panel = src.panel(base,book)
    moments, drops = evaluate(panel)
    tables = {'monthly.csv':panel[10],'clocks.csv':[r for t in panel.values() for r in t],
              'moments.csv':moments, 'omissions.csv':drops}
    result = dict(design=PLAN,sha256_lf=fingerprints(FILES),units=[len(t) for t in tables.values()],
                  profile=profile(moments,drops),
                  chronology={str(i):chronology(v) for i,v in panel.items()})
    return validate(finish(out,result,tables))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('base','book','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    rec = run(args.base,args.book,args.out)
    print(rec['units'],rec['chronology']['10'])
    for f,s in rec['profile']['prior'].items():
        print(f,s['expost'])
    if args.publish:
        write_json(OUT,rec)
