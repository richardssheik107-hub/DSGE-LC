"""Registered accounting follow-up. No changes to the 337/345 model comparisons."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import emp216_dynamic as d
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_emp216_dynamic_tail_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*d.FILES, d.OUT, DOC, Path(__file__).resolve()]))
DATES = months('2024-05', '2026-06')
ROUTES = ('sc', 'mica', 'salt')
TOL = PLAN['tolerance']


def direct(a, b):
    return float((a-a.mean())@(b-b.mean())/(len(a)-1))


def pairs(x):
    a, b = x[:-1], x[1:]
    p, spread, q, i = (a[:, j] for j in (0,3,1,2))
    pn, qn = b[:,0], b[:,1]
    u = pn-spread
    return [(p,pn), (spread,pn), (q,qn), (i,qn), (p,spread), (p,u), (spread,spread), (spread,u)]


def updates(a, b):
    """Add four adjacent pairs chronologically. Return the exact sample-covariance increments."""
    prior = direct(a[:20], b[:20])
    out = []
    for k in range(20,24):
        shift = (a[k]-a[:k].mean())*(b[k]-b[:k].mean())/(k+1)
        change = shift-prior/k
        new = prior+change
        require(abs(new-direct(a[:k+1],b[:k+1]))<TOL, 'Expanding-pair covariance')
        out.append((new, change))
        prior = new
    return out


def contributions(quantities):
    """Divisia log-mean identity including periods with unchanged total output."""
    total = quantities.sum(1)
    inc = np.diff(total)
    change = np.diff(np.log(total))
    factor = np.divide(change, inc, out=1./total[1:], where=inc!=0.)
    z = np.diff(quantities, axis=0)*factor[:, None]
    require(np.max(abs(z.sum(1)-change))<TOL, 'Log-mean partition')
    return z


def calendar(tons):
    days = np.array([monthrange(*(int(q) for q in t.split('-')))[1] for t in DATES])
    per_day = tons/days[:, None]
    rates = np.diff(np.log(per_day.sum(axis=1)))
    duration = np.diff(np.log(days))
    growth = np.diff(np.log(tons.sum(axis=1)))
    require(np.max(abs(growth-rates-duration))<TOL, 'Calendar / daily identity')
    components = dict(monthly=contributions(tons), daily=contributions(per_day))
    table, route = [], []
    for key,n in d.PLAN['periods'].items():
        for omit, sel in enumerate(d.s.e.pair.excludes(n), -1):
            i = sel[:-1][np.diff(sel)==1]
            def entry(x, y):
                return direct(x[i], y[i+1])
            value = entry(growth, growth)
            split = dict(daily=entry(rates, rates), rate_days=entry(rates, duration),
                         days_rate=entry(duration, rates), days=entry(duration, duration))
            require(abs(value-sum(split.values()))<TOL, 'Day contribution')
            mode = dict(period=key, omit=omit, pairs=len(i))
            table.append(dict(mode, monthly=value, **split))
            for label, A in components.items():
                cells = {k+'_'+l:entry(a,b) for k,a in zip(ROUTES,A.T,strict=True)
                         for l,b in zip(ROUTES,A.T,strict=True)}
                require(abs(sum(cells.values())-table[-1][label])<TOL, 'Nine signed route terms')
                route.append(dict(mode, metric=label, **cells))
    return table, route


def sign_example(X):
    """An explicit admissible quote path from the linear term, not a minimum or maximum."""
    q = d.parts(X, np.arange(len(X)))['p_next_p']
    sign = np.where(q[0,1:]<0., -1., 1.)
    result = []
    for y in (-sign, sign):
        x = X@np.r_[1.,y]
        result.append(direct(x[:-1,0], x[1:,0]))
    return result


def run(root, join, dst):
    private_directory(dst)
    require(digest(d.OUT, True)==PLAN['dynamic_lf'] and PLAN['records']==d.FIELDS,
            'Unchanged 345 comparison')
    baseline = d.validate(read(d.OUT))
    check = {(r['period'], r['quote'], r['term']):r for r in baseline['primary']}
    layer = d.s.layer.validate(read(d.s.layer.OUT))
    raw = rows(join/'clocks.csv', layer['local_sha256']['clocks.csv'])
    histories = []
    for rank in range(1,11):
        sub = [r for r in raw if int(r['rank'])==rank]
        require([r['month'] for r in sub]==DATES, 'Common 26 levels')
        histories.append([[float(r[k]) for k in ROUTES] for r in sub])
    tons = np.array(histories)
    require(tons.min()>0 and np.max(abs(tons-tons[0]))==0., 'Count each production path once')
    output, route = calendar(tons[0])
    shifts, paths = [], []
    for (rank,quote), X, old, new, *_ in d.s.prices(root, join, 'extended'):
        for period,n in d.PLAN['periods'].items():
            low, high = sign_example(X[:n-1,:,:n+1])
            paths.append(dict(period=period, rank=rank, quote=quote, down=low, up=high))
        for source,x in zip(d.PLAN['sources'], (old,new), strict=True):
            for term,(a,b) in zip(d.FIELDS, pairs(x), strict=True):
                if rank==10:
                    for period,n in d.PLAN['periods'].items():
                        require(abs(direct(a[:n-2],b[:n-2])-check[period,quote,term][source])<TOL,
                                'Day-10 frozen covariances')
                for month,(new_value,change) in zip(DATES[22:],updates(a,b),strict=True):
                    shifts.append(dict(rank=rank, quote=quote, source=source, term=term, month=month,
                                       level=new_value, change=change))
    profile = []
    for term in d.FIELDS:
        for month in DATES[22:]:
            use = [r for r in shifts if r['term']==term and r['month']==month]
            # The choices are not independent. Aggregate only as sensitivity ranges.
            diff = np.array([r['change'] for r in use])
            profile.append(dict(term=term, month=month, negative=int(sum(diff<0.)),
                                low=float(diff.min()), high=float(diff.max()),
                                median=float(np.median(diff))))
    summary = []
    for period in d.PLAN['periods']:
        use = [r for r in output if r['period']==period]
        cases = [r for r in paths if r['period']==period and r['quote']=='close']
        ten, = [r for r in cases if r['rank']==10]
        summary.append(dict(period=period, n=len(use), base=use[0],
                           monthly_negative=sum(r['monthly']<0. for r in use),
                           daily_negative=sum(r['daily']<0. for r in use),
                           daily_min=min(r['daily'] for r in use), daily_max=max(r['daily'] for r in use),
                           quotes=ten, crossing=sum(r['down']<0.<r['up'] for r in cases)))
    info = dict(sha256_lf=fingerprints(FILES), plan=PLAN, profile=profile, summary=summary,
                aggregate_routes=[r for r in route if r['omit']==-1], accounting_only=True,
                counts=[len(shifts),len(output),len(route),len(paths)])
    return finish(dst, info, {'updates.csv':shifts, 'calendar.csv':output, 'routes.csv':route,
                              'switches.csv':paths})


def validate(info):
    check_hashes(info, FILES)
    require(info['plan']==PLAN and info['accounting_only'] and
            info['counts']==[1280,50,100,40] and len(info['aggregate_routes'])==4
            and len(info['summary'])==2 and len(info['profile'])==32, 'Accounting scope')
    for s, n in zip(info['summary'], (22,26), strict=True):
        b = s['base']
        require(b['pairs']==n-2 and s['n']==n+1 and
                0<=min(s['monthly_negative'],s['daily_negative'])<=max(
                    s['monthly_negative'],s['daily_negative'])<=n+1 and
                abs(b['monthly']-sum(b[k] for k in ('daily','rate_days','days_rate','days')))<TOL,
                'Calendar controls')
        for mode in ('monthly','daily'):
            z, = [x for x in info['aggregate_routes'] if x['period']==s['period'] and x['metric']==mode]
            require(abs(sum(z[i+'_'+j] for i in ROUTES for j in ROUTES)-b[mode])<TOL,
                    'Route identities')
    for r in info['profile']:
        require(r['low']<=r['median']<=r['high'] and 0<=r['negative']<=40, 'Finite range')
    return info


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','join','out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    result = validate(run(args.root, args.join, args.out))
    if args.publish:
        write_json(OUT, result)
    else:
        require(result==read(OUT), 'Replay')
