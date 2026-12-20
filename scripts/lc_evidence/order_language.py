"""Date-labelled order descriptions, tolling mentions, and outcomes kept strictly distinct."""
import argparse
import re
from pathlib import Path

import numpy as np

from . import schedule_clock as sc
from .record import (HERE,VERIFY,check_hashes,digest,finish,fingerprints,measurement,months,
                     private_directory,read,require,rows,write_json)

SPEC = HERE/'order_language_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_order_language_20261220.json'
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*sc.FILES,sc.OUT,sc.smm.OUT]))
STATS = ['lc_now','real_now','lc_next','lc_full','plan','next_error','paired_realized',
         'before5','after5','before10','after10']


def advance(m):
    year,n = map(int,m.split('-'))
    return f'{year+(n==12)}-{n%12+1:02d}'


def endpoints(daily,issue,n):
    a = [x for x in daily if x[0]<issue[:10]][-n-1:]
    b = [x for x in daily if x[0]>issue[:10]][:n+1]
    def report(r):
        if len(r)!=n+1:
            return None,''
        return float(100*np.log(r[-1][1]/r[0][1])),r[0][0]+'|'+r[-1][0]
    return report(a),report(b)


def code(text,m):
    key,marker,scope = PLAN['coding'].get(m,['absent','','unspecified'])
    if key=='absent':
        require(not re.search('订单|接单',text),'Unclassified mention '+m)
    else:
        require(marker in text,'Changed evidence '+m)
    return key,scope


def panel(base):
    from lxml import html
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    prior = base/'生产决策_20261220/产量预期'
    k = '产量版本.csv'
    meta = rows(home/'第一阶段交付_20261217'/k,read(sc.smm.PHASE1)['local_sha256'][k])
    market = rows(prior/'核算/clock.csv',read(sc.smm.OUT)['local_sha256']['clock.csv'])
    history = {r['month']:r for r in market}
    require(list(history)==months('2022-11','2025-09'),'SMM clock')
    quotes = [(t['date'],float(t['P'])) for t in measurement(home,'daily_local.csv','计算结果') if t['P']]
    require([t for t,p in quotes]==sorted(set(t for t,p in quotes)) and all(p>0 for t,p in quotes),'Daily quotes')
    items,registry = [],[]
    for info,obs in zip(meta,market,strict=True):
        m,issue = info['month'],info['published_at']
        english = m=='2024-08'
        src = home/('补充核验' if english else '来源原件')/(info['source_key']+'.html')
        require(m==obs['month'] and digest(src)==info['source_sha256']==obs['actual_sha256']
                and issue==obs['release'],'Original evidence')
        kind,scope,has = 'english','na',None
        if not english:
            pts = [''.join(s.strip() for s in x.itertext()) for x in
                   html.fromstring(src.read_text(encoding='utf8')).xpath('//p')]
            lfp = pts[pts.index('磷酸铁锂')+1]
            lc = ''.join(pts[pts.index('碳酸锂')+1:pts.index('氢氧化锂',pts.index('碳酸锂'))])
            kind,scope = code(lfp,m)
            has = bool(re.search('代工|代加工|委托加工',lc))
        tag = dict(month=m,issue=issue,label=kind,breadth=scope,tolling_mentioned=has,
                   url=info['source_url'],sha256=info['source_sha256'])
        registry.append(tag)
        nxt,full = advance(m),advance(issue[:7])
        def outcome(t):
            if t in history:
                require(history[t]['release']>issue,'Order of releases')
                return float(history[t]['actual_pct'])
        row = dict(**tag,next=nxt,first_full=full,lc_now=float(obs['actual_pct']),
                   real_now=float(obs['real'])*100,lc_next=outcome(nxt),lc_full=outcome(full),
                   plan=None,next_error=None,paired_realized=None)
        if nxt in history and history[nxt]['low']:
            following = history[nxt]
            require(following['reported']==issue and following['sha256']==tag['sha256'],'Same edition only')
            row['plan'] = (float(following['low'])+float(following['high']))/2
            row['paired_realized'] = row['lc_next']
            row['next_error'] = row['lc_next']-row['plan']
        for n in PLAN['windows']:
            for key,(val,dates) in zip(('before','after'),endpoints(quotes,issue,n),strict=True):
                row[key+str(n)] = val
                row[key+str(n)+'_dates'] = dates
        items.append(row)
    return registry,items


def effect(a,b):
    # Do not turn one-sided or empty groups into zero effects.
    if not a or not b:
        return dict(high=len(a),low=len(b),gap=None,leave=None)
    gap = float(np.mean(a)-np.mean(b))
    vals = []
    if min(len(a),len(b))>1:
        vals.extend(float(np.mean(np.delete(a,i))-np.mean(b)) for i in range(len(a)))
        vals.extend(float(np.mean(a)-np.mean(np.delete(b,i))) for i in range(len(b)))
    return dict(high=len(a),low=len(b),gap=gap,leave=[min(vals),max(vals)] if vals else None)


def results(data):
    a = {}
    for group,tags in PLAN['breadth'].items():
        for cut in ('all','outside_q1'):
            keep = [r for r in data if r['label'] in tags and
                    (group!='conservative' or r['breadth']=='market') and
                    (cut=='all' or int(r['month'][5:])>3)]
            for field in STATS:
                def subset(pos):
                    return [r[field] for r in keep if r[field] is not None and
                            (r['label'] in ('up','high'))==pos]
                a.setdefault(group+'_'+cut,{})[field] = effect(subset(True),subset(False))
    return a


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['month'] for r in v['source']]==months('2022-11','2025-09'),'Cohort')
    for t in v['results'].values():
        for obs in t.values():
            m = min(obs['high'],obs['low'])
            require((obs['gap'] is None)==(m==0) and (obs['leave'] is None)==(m<2),'Sparse cells')
            if m>=2:
                require(obs['leave'][0]-1e-9<=obs['gap']<=obs['leave'][1]+1e-9,'Deletion envelope')
        if t['plan']['gap'] is not None:
            require(abs(t['plan']['gap']+t['next_error']['gap']-t['paired_realized']['gap'])<1e-9,'Same-date identity')
    return v


def run(base,out):
    registry,items = panel(base)
    rec = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,source=registry,results=results(items)))
    return finish(private_directory(out),rec,{'dates.csv':items})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out,'Both paths')
        rec = run(opt.base,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    print(len(rec['source']),len(rec['results']))
