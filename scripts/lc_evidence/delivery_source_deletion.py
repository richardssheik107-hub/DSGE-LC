"""#507. Replay dated score pairs after removing shared monthly inputs."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_rescore as rescore
from .record import ROOT, digest, finish, fingerprints, months, private_directory, read, require, rows

news, market = rescore.news, rescore.MARKET
DOC = ROOT/'references/lc_evidence_delivery_source_deletion_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*news.FILES,Path(rescore.__file__),DOC,Path(__file__).resolve()]))
DATES = tuple(market.WINDOWS['all'])
POLICIES = tuple(rescore.REPORT.tag(*key,news.DEPTH) for key in rescore.ARRIVAL.keys())
METHODS = ('direct',*sorted(rescore.METHODS))
PAIRS = {'news_vs_fixed':('fixed','news'), 'fixed_vs_direct':('direct','fixed'),
         'news_vs_direct':('direct','news')}
RULES = ('adjacent','opening','span')
EPS = market.EPS


def dependencies(date, rule):
    """Use actual calendar lags, even across a missing target or a split window."""
    require(date in DATES and rule in RULES,'Registered main calendar')
    prior = market.PRIOR[date]
    if rule=='adjacent':
        return {prior,date}
    calendar = months('2024-06',date)
    opening = calendar[-4 if date==news.DELAYED else -3]
    return {opening,prior,date} if rule=='opening' else set(months(opening,date))


def masks(dates, rule):
    touched = [dependencies(d,rule) for d in dates]
    sources = sorted(set().union(*touched))
    return sources,np.array([[s not in uses for uses in touched] for s in sources],dtype=bool)


def deletion(y, old, new, dates, rule):
    """Recompute both normalized losses on every retained subpanel."""
    require(y.shape==old.shape==new.shape==(len(dates),len(market.TARGETS)) and
            len(set(dates))==len(dates) and np.isfinite([y,old,new]).all(),'Finite paired panel')
    sources, keep = masks(dates,rule)
    left, right = (old-y)**2, (new-y)**2
    den = (y*y).sum(0)
    valid = len(dates)>=3 and min(den)>EPS
    improves = valid and (np.sqrt(np.mean(left.sum(0)/den))-
                          np.sqrt(np.mean(right.sum(0)/den))>EPS and
                          np.all((left-right).sum(0)>=-EPS))
    detail = []
    for source, retained in zip(sources,keep,strict=True):
        denom = (y[retained]**2).sum(0)
        informed = bool(np.all(denom>EPS))
        delta = gain = None
        if informed:
            a = left[retained].sum(0)/denom
            b = right[retained].sum(0)/denom
            delta = float(np.mean((left-right)[retained].sum(0)/denom))
            gain = float(np.sqrt(np.mean(a))-np.sqrt(np.mean(b)))
        detail.append(dict(source_month=source,removed='|'.join(d for d,k in zip(dates,retained) if not k),
                           retained=int(retained.sum()),informative=informed,
                           **{'den_'+k:float(v) for k,v in zip(market.TARGETS,denom,strict=True)},
                           joint_gain=gain,normalized_gain=delta,win=informed and delta>EPS))
    wins = sum(d['win'] for d in detail)
    result = dict(total=len(sources),informative=sum(d['informative'] for d in detail),
                  min_retained=min((d['retained'] for d in detail),default=0),
                  wins=wins,robust=bool(improves and wins==len(sources)) if valid else None)
    return result,detail


def boolean(value):
    require(value in ('True','False'),'Recorded boolean')
    return value=='True'


def index(source, status, monthly):
    """Require the exact Cartesian product of successful arms and book rows."""
    require(source in (492,495),'Recognized score pair')
    expected = set(product(POLICIES,(*DATES,*news.TAIL.DATES)))
    accepted = set()
    for r in status:
        name,d = r['policy'],r['date']
        require((name,d) in expected,'Unique registered status date')
        expected.remove((name,d))
        if source==492:
            ok = boolean(r['fixed']),boolean(r['news'])
        else:
            ok = int(r['signed_missing'])==0,int(r['corrected_missing'])==0
            require(boolean(r['paired'])==all(ok) and (ok[0] or not ok[1]),'Nested #495 pair')
        if d in DATES:
            accepted.update((name,d,k) for k,v in zip(('fixed','news'),ok) if v)
    require(not expected,'Complete score status ledger')
    targets, data = {}, {}
    for row in monthly:
        d,name = row['date'],row['policy']
        if row['section']=='tail':
            require(d in news.TAIL.DATES,'Extension kept outside main windows')
            continue
        arm = row['variant'] if source==492 else {'489':'fixed','495':'news'}.get(str(row['source']))
        scope, method, variable = row['scope'],row['method'],row['variable']
        require(row['section']=='book' and (name,d,arm) in accepted and
                scope in market.QUANTITIES and method in METHODS and variable in market.TARGETS,
                'Known successful main arm')
        key = (name,d,arm,scope,method,variable)
        y, f = float(row['target']),float(row['forecast'])
        require(key not in data and np.isfinite([y,f]).all() and
                targets.setdefault((d,scope,variable),y)==y,'Unique row and common actuals')
        data[key] = f
    require(len(data)==len(accepted)*len(market.QUANTITIES)*len(METHODS)*len(market.TARGETS),
            'Complete forecast grid')
    pairs = {p:{d for d in DATES if all((p,d,k) in accepted for k in ('fixed','news'))}
             for p in POLICIES}
    return pairs,targets,data


def panel(name, scope, dates, targets, data):
    def matrix(value):
        return np.array([[value(d,k) for k in market.TARGETS] for d in dates]).reshape(len(dates),4)
    y = matrix(lambda d,k: targets[d,scope,k])
    values = {(arm,method):matrix(lambda d,k: data[name,d,arm,scope,method,k])
              for arm in ('fixed','news') for method in METHODS}
    require(np.array_equal(values['fixed','direct'],values['news','direct']),'Same direct benchmark')
    return y,values


def checks(y, old, new, dates, recorded):
    original = news.contrast(y,old,new,dates)
    require(original==recorded,'Exact #492 contrast on paired inputs')
    summary = dict(original_gain=original.get('joint_gain'),original_robust=original.get('robust'))
    trace = []
    for rule in RULES:
        test,detail = deletion(y,old,new,dates,rule)
        if rule=='adjacent' and 'robust' in original:
            require((test['total'],test['informative'],test['wins'],test['robust'])==
                    (original['linked_total'],original['linked_informative'],
                     original['linked_wins'],original['robust']),'Original linked deletion rule')
        summary.update({rule+'_'+k:v for k,v in test.items()})
        trace.extend(dict(rule=rule,**r) for r in detail)
    return summary,trace


def replay(report,status,monthly):
    source = report['id']
    pairs,targets,data = index(source,status,monthly)
    common = set.intersection(*pairs.values())
    summary,detail = [],[]
    for name,scope,window in product(POLICIES,market.QUANTITIES,P['windows']):
        full = market.WINDOWS[window]
        require(len(full)==P['windows'][window],'Fixed date window')
        score = report['scores'][name]['book'][scope+'_'+window]
        for cohort,dateset in [('available',pairs[name]),('common',common)]:
            dates = [d for d in full if d in dateset]
            same = (pairs[name]-common).isdisjoint(full)
            require((score['common'] is None)==same,'Original cross-policy intersection')
            prior = score['available'] if same else score[cohort]
            require(prior['n']==len(dates) and prior['expected']==len(full) and
                    prior['complete']==(len(dates)==len(full)),'Pair coverage')
            y,values = panel(name,scope,dates,targets,data)
            for method,(comparison,(old,new)) in product(METHODS[1:],PAIRS.items()):
                forecasts = dict(direct=values['fixed','direct'],fixed=values['fixed',method],
                                 news=values['news',method])
                recorded = (prior['comparisons'][method][comparison] if dates
                            else dict(n=0,status='insufficient_months_or_variation'))
                result,trace = checks(y,forecasts[old],forecasts[new],dates,recorded)
                labels = dict(source=source,policy=name,scope=scope,window=window,cohort=cohort,
                              method=method,comparison=comparison)
                summary.append(dict(**labels,paired=len(dates),expected=len(full),
                                    complete=prior['complete'],same_cohorts=same,**result))
                detail.extend(dict(**labels,**trial) for trial in trace)
    return summary,detail


def run(score_a, score_b, dest):
    """Only completed private scores. No branch search or access to candidate trees."""
    checked = rescore.compare(score_a,score_b)
    stamps, result = [], None
    for folder in (Path(score_a),Path(score_b)):
        f = folder/'audit.json'
        stamps.append(digest(f))
        report = read(f)
        require(report['id']==checked['id'],'Verified score identity')
        hashes = report['local_sha256']
        status = rows(folder/'status.csv',hashes['status.csv'])
        monthly = rows(folder/'monthly.csv',hashes['monthly.csv']) if 'monthly.csv' in hashes else []
        replica = replay(report,status,monthly)
        require(digest(f)==stamps[-1] and (result is None or replica==result),'Same A/B deletion replay')
        result = replica
    summary,detail = result
    tables = {'summary.csv':summary}
    if detail:
        tables['deletions.csv'] = detail
    record = dict(id=P['id'],source=checked['id'],arms=checked['arms'],score_audits=stamps,
                  comparisons=len(summary),deletions=len(detail),sha256_lf=fingerprints(FILES))
    return finish(private_directory(Path(dest)),record,tables)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('score-a','score-b','dest'):
        parser.add_argument('--'+key,type=Path,required=True)
    report = run(**vars(parser.parse_args()))
    print('Verified source-month deletions',report['source'],report['comparisons'],report['deletions'])
