"""Resolve the omitted May 2023 forecast unit and audit the quantities on matched dates."""
import argparse
from datetime import datetime
from pathlib import Path
import re

import numpy as np

from . import execution_residual as er
from .record import (ROOT,VERIFY,read,require,close,rows,digest,check_hashes,
                     fingerprints,finish,write_json,private_directory)

pi = er.pi
lv = pi.empirical.lv
REF = ROOT/'references/lc_evidence_plan_units_20261220.json'
OUT = VERIFY/'lc_evidence_plan_units_20261220.json'
FILES = [*er.FILES,er.OUT,REF,Path(__file__).resolve()]
PLAN = dict(window=pi.PLAN['window'],target='2023-05',conflict='2024-06',paths=er.PLAN['paths'],
            cases=er.PLAN['details'],seed=er.PLAN['seed'],
            note='New quantity evidence for a previous omission only. Keep all previous results. '
                 'One-to-one firm coverage and later survey revisions not observable. '
                 'Guard dates with missing May units and the distinct June conflict. '
                 'Examine the price reversal in the selected May-June pair after seeing leverage.')


def evidence(folder):
    from bs4 import BeautifulSoup
    v = read(REF)
    signatures = {}
    for t in v['records']:
        p = folder/t['name']
        require(p.stat().st_size==t['bytes'] and digest(p)==t['sha256'],'Raw HTML')
        body = BeautifulSoup(p.read_text(encoding='utf8'),'html.parser')
        text = re.sub(r'\s+',' ',body.get_text(' ',strip=True))
        date = datetime.fromisoformat(t['publication_bjt'])
        en = ('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()[date.month-1]+
              f' {date.day}, {date.year} '+date.strftime('%H:%M')+' (GMT+8)')
        require(t['publication_bjt'] in text or en in text,'Release time')
        signatures[p.stem] = text
    def extract(key,rule):
        m = re.search(rule,signatures[key],re.I)
        require(m is not None,'Unverified level '+key)
        return int(m.group(1).replace(',',''))
    previous = extract('month1',r'carbonate output stood at ([\d,]+) mt in April, down 9%')
    forecast = extract('month1',r'lithium carbonate output will stand at ([\d,]+) mt in May, up 23%')
    cn = extract('month2',r'预计约为(\d+)吨，环比增长23%')
    actual = extract('smm1',r'lithium carbonate output stood at ([\d,]+) mt in June, up 23%')
    late = extract('smm0',r'lithium carbonate in China for June is ([\d,]+) mt, up 4%')
    before = extract('smm0',r'lithium carbonate production in May was ([\d,]+) mt, up 18%')
    june = extract('smm2',r'lithium carbonate production in June was ([\d,]+) mt, up 5.93%')
    require(forecast==cn and round((forecast/previous-1)*100)==23,'May corroboration')
    return dict(april=previous,may=forecast,june_actual=actual,later_forecast=late,
                later_base=before,later_june=june)


def load(base,src):
    src_dir = base/'生产决策_20261220/产量预期/实物量级'
    def table(k):
        return {r['month']:r for r in rows(src_dir/k,read(lv.OUT)['local_sha256'][k])}
    levels = table('levels.csv')
    wrong = table('coverage.csv')[PLAN['conflict']]
    r = levels['2023-05']
    require(r['omitted']=='True' and int(float(r['projected_t']))==src['may'] and
            float(r['lag'])==src['april'] and float(levels['2023-06']['actual_t'])==src['june_actual'],
            'Old bulletin identity')
    require(wrong['status']=='conflict' and PLAN['conflict'] not in levels and
            src['later_base']==float(levels['2024-05']['actual_t']) and
            src['later_june']==float(levels['2024-07']['lag']),'July base')
    conflict = dict(official_en=src['later_forecast'],official_cn=float(wrong['forecast_raw_scaled']),
                    minimum=src['later_base']*1.035,maximum=src['later_base']*1.045)
    require(min(conflict['official_cn'],conflict['official_en'])>conflict['maximum'],'Conflict')
    panel = base/'合同与生产_20261220/排产分解/正式核验/monthly.csv'
    raw = rows(panel,read(pi.empirical.OUT)['local_sha256'][panel.name])[:28]
    ms = [r['month'] for r in raw]
    require(ms==pi.empirical.months(*PLAN['window']),'History')
    old = {r['month'] for r in rows(panel.with_name('adjacent.csv'),
                        read(pi.empirical.OUT)['local_sha256']['adjacent.csv'])}
    physical = []
    for j,t in enumerate(raw):
        month = t['month']
        prev = '2022-11' if not j else ms[j-1]
        if month not in levels or prev not in levels:
            continue
        current,lag = levels[month],levels[prev]
        for z in [current,lag]:
            require(z['omitted']=='False' or z['month']==PLAN['target'],'Additional omission')
        q0,q1,F = (float(lag['actual_t']),float(current['actual_t']),float(current['projected_t']))
        close(float(current['lag']),q0)
        p,y,b,r = [float(t[k]) for k in ('lag_price','book','miss','plan')]
        a,h = [float(current[k]) for k in ('actual_half','forecast_half')]
        gap = np.log(q1/F)
        first,planned = np.log(q1/q0),np.log(F/q0)
        close(first,planned+gap)
        close(gap,float(current['quantity_gap']))
        physical.append(dict(i=j,month=month,p=p,q=y,announced=r,headline=b,book=y-r,physical=gap,
            actual=first,planned=planned,tonnes=q1-F,
            low=np.log((q1-a)/(F+h)),high=np.log((q1+a)/(F-h)),old=month in old))
    require(len(old)==16 and len(physical)==18 and
            {r['month'] for r in physical}-old=={'2023-05','2023-06'},'Unexpected dates')
    return raw,physical,conflict


def compare(data,load):
    def col(k):
        return np.array([r[k] for r in data])
    p = pi.center(col('p'))
    q = pi.center(col('q'))
    u = col('physical')
    V = float(q@q)
    V1 = float(pi.center(col('actual'))@pi.center(col('actual')))
    W = np.eye(28)[col('i')]
    W = W.T@(np.eye(len(data))-1/len(data))@W
    def level(lo,hi):
        return [float(k(p*lo,p*hi).sum()/V1) for k in [np.minimum,np.maximum]]
    return dict(n=len(data),main=float(p@col('book')/V),released=float(p@col('headline')/V),
                tonnes_same_scale=float(p@u/V),tonnes=float(p@u/V1),
                print_range=level(col('low'),col('high')),**er.compress(W,load))


def leverage(raw,physical):
    def col(k):
        return np.array([float(r[k]) for r in raw])
    p,q = pi.center(col('lag_price')),pi.center(col('book'))
    u = pi.center(col('book')-col('plan'))
    den = float(q@q)
    pair = []
    for z in physical:
        if not z['old']:
            j = z['i']
            # Preserve the full-sample mean subtraction for subset attribution.
            pair.append(dict(month=z['month'],difference=z['tonnes'],issued=z['headline'],
                             real=z['physical'],version=z['book']-z['headline'],
                             contribution=float(p[j]*u[j]/den),
                             change=float(p[j]*(z['physical']-z['book'])/den)))
    D = float(p@u/den)
    close(D,read(er.OUT)['target'][0])
    return dict(full=D,pair=pair,share=sum(r['contribution'] for r in pair)/D,
                mixed_sensitivity=D+sum(r['change'] for r in pair))


def draws(load,sub):
    # Same dates and same simulation paths as 48f. Matched 16/18 only. Recenter after subsetting.
    m = er.frontier.revision.grid.rv.Reserved(**er.frontier.revision.PLAN['anchor'])
    tape = er.generate()
    eps = m.eps[tape,:3].reshape(len(tape),-1)
    for name,group,score in sub:
        for j in PLAN['cases']:
            z = load[j][:,[t['i'] for t in group]]
            # The two price correlation diagnostics are not used in this comparison.
            stat,_ = er.distribution(z,eps,score['print_range'][0],[score['tonnes'],0.,0.])
            yield dict(label=name,id=j,n=stat['n'],reached=stat['above'][0],
                       low=stat['lower_print'],quantiles=stat['quantiles'])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['simulation'])==8 and
            list(v['comparisons'])==['old','resolved','without_may','without_june','without_both'],
            'Sample')
    s = v['comparisons']
    require(s['old']==s['without_both'] and s['resolved']['n']==18 and
            s['old']['n']==16 and s['without_may']['n']==s['without_june']['n']==17,'Dates')
    close(s['old']['tonnes_same_scale'],read(er.OUT)['checks'][1]['tons'])
    require([r['difference'] for r in v['influence']['pair']]==[-174.,4141.],'Quantities')
    for row in s.values():
        require(row['print_range'][0]<=row['tonnes']<=row['print_range'][1],'Bounds')
    for t in v['simulation']:
        require(t['n']==PLAN['paths'] and 0<=t['reached']<=t['low']<=t['n'],'Draws')
    return v


def run(base,original,source,out):
    private_directory(out)
    sig = fingerprints(FILES)
    evidence_set = evidence(original)
    raw,levels,conflict = load(base,evidence_set)
    filters = np.stack(list(er.filters(source)))
    def remove(omit):
        return [p for p in levels if p['month'] not in omit]
    groups = dict(old=[r for r in levels if r['old']],resolved=levels,
                  without_may=remove(['2023-05']),without_june=remove(['2023-06']),
                  without_both=remove(['2023-05','2023-06']))
    comparisons = {k:compare(v,filters) for k,v in groups.items()}
    sims = list(draws(filters,[(k,groups[k],comparisons[k]) for k in ['old','resolved']]))
    require(sig==fingerprints(FILES),'Version')
    v = validate(dict(plan=PLAN,sha256_lf=sig,evidence=evidence_set,conflict=conflict,
                      comparisons=comparisons,simulation=sims,influence=leverage(raw,levels)))
    return finish(out,v,{'matched.csv':levels})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','original','source','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    r = run(a.base,a.original,a.source,a.out)
    if a.publish:
        write_json(OUT,r)
    print(r['comparisons']['resolved'])
