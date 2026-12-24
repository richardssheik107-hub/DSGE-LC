"""Publication-time stock ledger. Keep stale, reused, and unavailable months explicit."""
import argparse
from pathlib import Path

import numpy as np

from . import plan_levels as pl
from .record import (ROOT,VERIFY,check_hashes,close,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

ex = pl.ex
DOC = ROOT/'references/lc_evidence_available_stocks_plan_20261225.json'
OUT = VERIFY/'lc_evidence_available_stocks_20261225.json'
FILES = [*pl.FILES,pl.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
CLOCKS = ['prior','stamp','date','fixed']
MODES = ['raw','close','settlement']


def index(t):
    y,m = map(int,t.split('-'))
    return y*12+m


def latest(table,t,release,clock):
    require(clock in CLOCKS,'Clock')
    u = ex.pe.lag(t)
    if clock=='prior':
        return u
    eligible = [k for k,v in table.items() if k<t and
                (v['published'][:10]<release[:10] if clock=='date' else v['published']<release)]
    eligible.sort()
    if clock=='fixed':
        a = ex.pe.lag(u)
        return a if a in eligible and ex.pe.lag(a) in eligible else None
    if len(eligible)<2 or ex.pe.lag(eligible[-1])!=eligible[-2]:
        return None
    return eligible[-1]


def load(night,src,terms):
    observed = pl.validate(read(pl.OUT))
    previous = ex.validate(read(ex.OUT))
    reported = rows(src/'history.csv',previous['local_sha256']['history.csv'])
    data = rows(terms/'terms.csv',observed['local_sha256']['terms.csv'])
    table = {}
    for source,path in [(ex.se,night/'调查扩展A/月度/articles.csv'),(ex.sf,night/'调查延续A/月度/late.csv')]:
        for r in rows(path,read(source.OUT)['local_sha256'][path.name]):
            key = r['month']
            if key in table:
                require(key=='2026-02' and all(table[key][k]==r[k] for k in
                        ('source_url','published','stock_mysteel')),'Link')
            table[key] = r
    require(list(table)==ex.months('2024-01','2026-06'),'Continuous inventory vintages')
    out = []
    for z,r in zip(data,reported,strict=True):
        t = r['month']
        require(z['month']==t,'Matched target')
        item = {k:float(z[k]) for k in ('nominal','x','y','f','miss','plan_to_plan','remove_last_miss',
                                         'current_miss','close_basis','settlement_basis')}
        for c in CLOCKS:
            m = latest(table,t,r['plan_release'],c)
            v = ex.pe.lag(m) if m else None
            a = dict(**item,month=t,clock=c,plan_date=r['plan_release'],first=v or '',last=m or '',
                     asof=max(table[k]['published'] for k in (m,v)) if m else '',
                     age=index(t)-index(m) if m else None)
            a['x'] = float(table[m]['stock_mysteel'])/float(table[v]['stock_mysteel'])-1 if m else None
            if c=='prior':
                close(a['x'],item['x'],1.e-14)
            elif m:
                require(a['asof']<a['plan_date'],'Unavailable release')
            out.append(a)
    return out


def counts(a):
    return dict(n=len(a),older=sum(r['age']>1 for r in a),ages=[r['age'] for r in a],
                reused=len(a)-len({r['last'] for r in a}))


def one(a,mode):
    if len(a)<(4 if mode=='raw' else 8):
        return None
    control = [] if mode=='raw' else ['nominal',mode+'_basis']
    x = ex.vector(a,'x')
    if np.ptp(x)<1.e-12:
        return None
    return pl.contributions(a,control)


def sensitivity(data,mode):
    full = one(data,mode)
    if full is None:
        return None
    def monthset(r):
        t = r['month']
        used = {t,ex.pe.lag(t),r['last'],r['first']}
        if mode!='raw':
            used.add(ex.pe.lag(ex.pe.lag(t)))
        return used
    months = sorted(set().union(*map(monthset,data)))
    cuts = dict(target=[data[:i]+data[i+1:] for i in range(len(data))],
                source=[[r for r in data if k not in monthset(r)] for k in months])
    report = dict(full=full)
    for k,samples in cuts.items():
        results = [one(a,mode) for a in samples]
        valid = [r for r in results if r is not None]
        report[k] = dict(total=len(samples),defined=len(valid),smallest=min(map(len,samples)),
                         ranges={v:[min(r[v] for r in valid),max(r[v] for r in valid)] for v in full}
                         if valid else {})
    return report


def analyze(panel):
    result = {}
    for name,dates in [('early',ex.EARLY),('primary',ex.NEW)]:
        out = {}
        for clock in CLOCKS:
            all_rows = [r for r in panel if r['month'] in dates and r['clock']==clock]
            require([r['month'] for r in all_rows]==dates,'All months retained')
            valid = [r for r in all_rows if r['age'] is not None]
            common = {r['month'] for r in valid}
            ex_post = [r for r in panel if r['clock']=='prior' and r['month'] in common]
            out[clock] = dict(**counts(valid),missing=[k for k in dates if k not in common],
                             same_subset={m:one(ex_post,m) for m in MODES},
                             scores={m:sensitivity(valid,m) for m in MODES})
        result[name] = out
    return result


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==['early','primary'],'Predeclared comparison')
    baseline = pl.validate(read(pl.OUT))
    for key,out in v['windows'].items():
        for clock in CLOCKS:
            panel = out[clock]
            require(panel['n']+len(panel['missing'])==(14 if key=='early' else 10) and
                    len(panel['ages'])==panel['n'] and 0<=panel['reused']<=panel['n'],'Coverage')
            for tag in MODES:
                s = panel['scores'][tag]
                if s:
                    require(s['target']['total']==panel['n'],'All targets')
                    for k in ('source','target'):
                        require(0<=s[k]['defined']<=s[k]['total'],'All applicable omissions')
        for mode in MODES:
            for k,x in baseline['results'][key][mode]['log'].items():
                close(x,out['prior']['scores'][mode]['full'][k],1.e-12)
    return v


def run(night,src,terms,out):
    private_directory(out)
    panel = load(night,src,terms)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),windows=analyze(panel)))
    return finish(out,v,{'release_pairs.csv':panel})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('night','src','terms','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.night,a.src,a.terms,a.out)
    for k,d in v['windows'].items():
        for c,b in d.items():
            z = b['scores']['raw']
            print(k,c,b['ages'],b['missing'],b['reused'],z['full'],z['source']['ranges']['plan_change'])
    if a.publish:
        write_json(OUT,v)
