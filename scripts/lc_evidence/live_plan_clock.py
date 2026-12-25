"""#433. Additive timing of same-expiry nominal returns, without inferring intraday order."""
import argparse
from itertools import product
from math import fsum, log, sqrt
from pathlib import Path

from . import live_curve as curve, live_plan as plan
from .live_paired_public import redact
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_plan_clock_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
BASE = DOC.with_name('lc_evidence_live_scale_decision_20261225.json')
BOOKS = VERIFY/'lc_evidence_live_announced_20261225.json'
FILES = list(dict.fromkeys([*curve.FILES,curve.OUT,*plan.FILES,plan.OUT,BOOKS,BASE,DOC,Path(__file__).resolve()]))
KEYS = [*P['legs'],'total']
MARKS = ['d0','b','a','d']
GROUPS = P['group_sizes']


def segment(days,stamp,d0,d):
    """Publication-day prices never identify a pre/post return within the day."""
    event = stamp[:10]
    bracket = plan.old.bracket(days,stamp)
    b = bracket['pre']
    require(d0<=b<event<=d,'Bulletin not between quote anchors')
    if event==d:
        return [d0,b,None,d]
    a = bracket['post']
    require(event<a<=d,'No A within quote horizon')
    return [d0,b,a,d]


def split(prices):
    start,b,a,end = prices
    r = dict(before=log(b/start),across=None,after=None,unresolved=None,total=log(end/start))
    if a is None:
        r['unresolved'] = log(end/b)
    else:
        r.update(across=log(a/b),after=log(end/a))
    require(abs(fsum(r[k] or 0 for k in (*P['legs'],'unresolved'))-r['total'])<2e-14,
            'Components do not sum to matched return')
    return r


def decompose(data,signal):
    """All three legs share the total-return norm. No need for positive leg variance."""
    def centered(key):
        x = [r[key] for r in data]
        avg = fsum(x)/len(x)
        return [v-avg for v in x]
    def dot(a,b):
        return fsum(u*v for u,v in zip(a,b,strict=True))
    require(len(data)>=3 and all(r['unresolved'] is None for r in data),'Complete intervals only')
    x,y = centered(signal),centered('total')
    norm = sqrt(dot(x,x)*dot(y,y))
    require(norm>0,'Constant signal or total')
    parts = {k:dot(x,centered(k))/norm for k in KEYS}
    require(abs(fsum(parts[k] for k in P['legs'])-parts['total'])<1e-12,'Additive correlation')
    return parts


def check_ledger(live,v):
    ref = read(BASE)
    require(ref['id']==429 and ref['dates']==P['dates'] and P['tenth']==10,'#429 window')
    for mod in [plan,curve]:
        check_hashes(read(mod.OUT),mod.FILES)
        require(read(BOOKS)['sha256_lf'][mod.OUT.relative_to(ROOT).as_posix()]==digest(mod.OUT,True),
                'Same archive as #396')
    def table(folder,mod,file):
        return rows(live/(folder+v)/file,read(mod.OUT)['local_sha256'][file])
    issues = mapped(table('排产',plan,'issues.csv'),'target')
    prices = mapped([r for r in table('曲线',curve,'strip.csv') if r['rank']=='10'],'month')
    old = table('排产',plan,'windows.csv')
    matched = [r for r in table('曲线',curve,'matched.csv') if r['rank']=='10']
    windows = {(r['target'],r['mark'],r['window']):r for r in old}
    links = {(r['month'],r['quote']):r for r in matched}
    require(len(old)==len(windows) and len(links)==len(matched),'Unique calendar keys')
    return issues,prices,windows,links


def verify_legs(windows,row,legs):
    for leg,kind in [('across','around'),('after','later')]:
        w = windows[row['month'],row['quote'],kind]
        start,end = ('b','a') if leg=='across' else ('a','d')
        n = row[leg+'_days']
        require(w['contract']==row['contract'] and w['begin_day']==row[start] and
                w['end_day']==row[end] and int(w['intervals'])==n and
                float(w['begin_value'])==row[start+'_price'] and float(w['end_value'])==row[end+'_price']
                and abs(float(w['raw'])-100*legs[leg]/sqrt(n))<5.1e-9,'Original #359 leg')


def inspect_bar(raw,day,code,anchor):
    z = raw[code].get(day)
    require(z is not None,'Expected daily bar')
    if float(z['s'])!=0:
        return curve.src.quote(raw,day,code)
    # An absent interior settlement cannot enter a log or be imputed from the close.
    o,h,l,c,v,p = (float(z[k]) for k in 'ohlcvp')
    require(not anchor and all(x.is_integer() for x in (o,h,l,c,v,p)) and
            min(v,p)>0 and 0<l<=min(o,c)<=max(o,c)<=h,'Missing settlement at anchor or invalid bar')
    return dict(close=c,settle=None,vol=v,interest=p,in_range=False)


def collect(study,v):
    issues,prices,windows,links = check_ledger(study/'实据校核_20261225',v)
    days,_,raw,_ = plan.old.src.market(study/'真实校准_20261225')
    rows_out, exceptions = [],[]
    for month in months(*P['dates']):
        prev = plan.old.src.shift(month,-1)
        f,g = prices[prev],prices[month]
        t,prior = issues[month],issues[prev]
        code = curve.src.name(month,1)
        d0,d = f['day'],g['day']
        require(t['direct']=='1' and t['forecast']==prior['release'] and
                t['plan_source']==prior['report_source'] and float(t['prior'])==float(prior['reported']) and
                t['forecast'][:10]<=d<t['release'][:10] and f['code2']==g['code1']==code and
                all([day for day in days if day[:7]==m][9]==x for m,x in [(prev,d0),(month,d)]),
                'Published issue, expiry or trading rank')
        points = segment(days,t['forecast'],d0,d)
        _,b,a,_ = points
        daily = days[days.index(d0):days.index(d)+1]
        bars = {day:inspect_bar(raw,day,code,day in points) for day in daily}
        require(all(z['vol'] and z['interest'] for z in bars.values()),'Missing or inactive daily quote')
        flags = [day for day,z in bars.items() if not z['in_range']]
        x,y = float(t['prior']),float(t['planned'])
        dx,dy = float(t['prior_half']),float(t['plan_half'])
        require(x>dx>0 and y>dy>0,'Positive displayed quantities')
        entry = dict(month=month,period='initial' if month<=P['initial_end'] else 'extension',
                     contract=code,forecast=t['forecast'],source=t['plan_source'],flags=t['flags'],
                     prior=x,planned=y,prior_half=dx,plan_half=dy,plan=log(y/x),
                     primary_after=log(float(g['q'])/float(f['q'])), **dict(zip(MARKS,points)),
                     before_days=daily.index(b),across_days=daily.index(a)-daily.index(b) if a else None,
                     after_days=len(daily)-1-daily.index(a) if a else None,
                     unresolved_days=None if a else len(daily)-1-daily.index(b),daily_rows=len(daily),
                     outside=len(flags),missing=sum(bars[day]['settle'] is None for day in flags),
                     bad_end=int(any(day in points for day in flags)))
        exceptions.extend(dict(month=month,contract=code,day=day,key=day in points,
                               **{k:raw[code][day][k] for k in 'lhs'}) for day in flags)
        for quote in P['series']:
            vals = [bars[day][quote] if day else None for day in points]
            legs = split(vals)
            z = links[month,quote]
            require((z['origin'],z['day'],z['next_day'],z['contract'])==(prev,d0,d,code) and
                    vals[0]==float(f[quote+'2']) and vals[-1]==float(g[quote+'1']) and
                    abs(float(z['fixed'])-legs['total'])<2e-12,'#361 nominal matched return')
            row = dict(**entry,quote=quote,**{k+'_price':v for k,v in zip(MARKS,vals)},**legs)
            if month in plan.TARGET:
                verify_legs(windows,row,legs)
            rows_out.append(row)
    return rows_out,exceptions


def specs():
    return product(GROUPS,[*P['samples'],P['quality_addendum']['sample']],P['series'],P['signals'])


def summarize(ledger):
    core = [r for r in ledger if r['quote']=='close']
    early = [r for r in core if r['a']]
    require([r['month'] for r in core if not r['a']]==[P['same_day']] and
            len(core)==23 and len(early)==22,'Calendar coverage')
    sizes = dict(months=len(core),same_day=len(core)-len(early),before_month=sum(
                 r['forecast'][:7]<r['month'] for r in early),overlap=sum(r['month'] in plan.TARGET for r in early),
                 marked=sum(bool(r['flags']) for r in early),rows=sum(r['daily_rows'] for r in core),
                 outside=sum(r['outside'] for r in core),bad_end=sum(r['bad_end'] for r in core),
                 missing=sum(r['missing'] for r in core),
                 two_steps=sum(r['across_days']==2 for r in early),no_post=sum(r['after_days']==0 for r in early))
    results,omissions = [],[]
    for group,subset,quote,signal in specs():
        data = [r for r in ledger if r['quote']==quote and r['a'] and
                (group=='early' or group==r['period']) and (subset=='all' or
                (not r['bad_end'] if subset=='clean_endpoints' else not r['outside']))]
        meta = dict(group=group,sample=subset,quote=quote,signal=signal)
        full = decompose(data,signal)
        deletes = [dict(**meta,omitted=r['month'],**decompose(data[:i]+data[i+1:],signal))
                   for i,r in enumerate(data)]
        omissions.extend(deletes)
        span = {k:[min(r[k] for r in deletes),max(r[k] for r in deletes)] for k in KEYS}
        results.append(dict(**meta,n=len(data),estimate=full,leave_one=span))
    return sizes,results,omissions


def validate(cert):
    check_hashes(cert,FILES)
    counts = cert['coverage']
    require(cert['id']==433 and cert['replicas']==['A','B'] and cert['dates']==P['dates'] and
            counts['months']==23 and counts['same_day']==1 and counts['overlap']==11 and
            (counts['bad_end'],counts['outside'],counts['rows'],counts['missing'])==(1,2,486,1) and
            set(cert['local_sha256'])=={'segments.csv','exceptions.csv','deletions.csv'},'Coverage')
    seen = {}
    for r,expected in zip(cert['comparisons'],specs(),strict=True):
        g,s,q,x = expected
        drop = {'all':0,'clean_endpoints':1,'clean_daily':2}[s] if g!='extension' else 0
        require((r['group'],r['sample'],r['quote'],r['signal'])==expected and
                r['n']==GROUPS[g]-drop,'Report windows')
        if s!='all' and 'rounded_total' in r:
            require(set(r)=={'sample','group','quote','signal','n','rounded_total'} and
                    abs(r['rounded_total'])<=1. and round(r['rounded_total'],2)==r['rounded_total'],
                    'Only rounded totals for overlapping samples')
            continue
        parts = r['estimate']
        require(set(parts)==set(r['leave_one'])==set(KEYS) and abs(parts['total'])<=1+1e-12 and
                abs(fsum(parts[k] for k in P['legs'])-parts['total'])<1e-12 and
                all(lo<=hi for lo,hi in r['leave_one'].values()),'Contributions')
        if g=='extension' and s!='all':
            require(seen[g,'all',q,x]==(parts,r['leave_one']),'Extension should not change')
        seen[expected] = parts,r['leave_one']
    return cert


def run(study,version,dest,match=None,publish=False):
    require((version=='B')==bool(match) and (not publish or match),'A then B')
    require(not dest.resolve().is_relative_to(ROOT),'Outside repository only')
    ledger,exceptions = collect(study,version)
    counts,results,deletes = summarize(ledger)
    info = dict(id=433,dates=P['dates'],sha256_lf=fingerprints(FILES),
                coverage=counts,comparisons=results)
    tables = {'segments.csv':ledger,'exceptions.csv':exceptions,'deletions.csv':deletes}
    finish(private_directory(dest),info,tables)
    if match:
        require(dest.resolve()!=match.resolve() and read(match/'audit.json')==info and all(
                digest(match/key)==value for key,value in info['local_sha256'].items()),'A/B disagreement')
        cert = validate(dict(**info,replicas=['A','B']))
        if publish:
            write_json(OUT,redact('plan_clock',cert))
    print(version,counts,'comparisons',len(results),'deletions',len(deletes))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    run(args.study,args.version,args.dest,args.match,args.public)
