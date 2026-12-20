"""Common-month comparison, explicit temporal support and calendar confounding checks."""
import argparse
from calendar import monthrange
from itertools import combinations
from pathlib import Path

import numpy as np

from . import order_language as lang
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,
                     require,rows,write_json)

OUT = VERIFY/'lc_evidence_order_match_20261220.json'
FILES = [*lang.FILES,lang.OUT,Path(__file__).resolve()]
FIELDS = ['before5','after5','before10','after10','plan','paired_realized','next_error','lc_full']
TAGS = ['up','down','high','low']
PLAN = dict(fields=FIELDS,tags=TAGS,choice='Common rows after inspecting variable-sized results. Keep every explicit directional statement, include or omit each level-only mention. Not 16 independent samples. Dates of order descriptions are dates of reports, different from order placement. No selection on prices or output.')


def per_day(g,m):
    def days(s):
        return monthrange(*map(int,s.split('-')))[1]
    return 100*((1+g/100)*days(m)/days(lang.advance(m))-1)


def common(row):
    if row['label'] not in TAGS or not all(row[k] not in (None,'') for k in FIELDS):
        return None
    return dict(month=row['month'],issue=row['issue'],label=row['label'],
                strong=row['label'] in ['high','up'],**{k:float(row[k]) for k in FIELDS},
                plan_daily=per_day(float(row['plan']),row['month']),
                actual_daily=per_day(float(row['paired_realized']),row['month']))


def compare(data):
    def split(side):
        return [r for r in data if r['strong']==side]
    a,b = split(True),split(False)
    require(min(len(a),len(b))>0,'Groups')
    def shared(f):
        return sorted(set(f(t) for t in a)&set(f(t) for t in b))
    result = dict(n=[len(a),len(b)],overlap=shared(lambda t:t['month'][5:]),
                  targets=shared(lambda t:lang.advance(t['month'])[5:]),
                  issue_month=shared(lambda t:t['issue'][5:]),
                  off_winter=[sum(t['month'][5:] not in ('12','01','02','03') for t in v) for v in (a,b)])
    for k in FIELDS+['plan_daily','actual_daily']:
        x,y = [np.array([r[k] for r in z]) for z in (a,b)]
        result[k] = dict(gap=float(x.mean()-y.mean()),median=float(np.median(x)-np.median(y)),
                         pairs=float((x[:,None]-y[None,:]).mean()))
        close(result[k]['gap'],result[k]['pairs'])
    return result


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['sets'])==16 and len(v['months'])==12,'Sets')
    for t in v['sets']:
        close(t['paired_realized']['gap'],t['plan']['gap']+t['next_error']['gap'])
        require(sum(t['n'])==8+len(t['added']) and t['off_winter'][1]==0,'Timing')
    return v


def run(folder,out):
    src = lang.validate(read(lang.OUT))
    tab = rows(folder/'dates.csv',src['local_sha256']['dates.csv'])
    u = [r for r in map(common,tab) if r]
    core = [r for r in u if r['label'] in ('up','down')]
    extra = [r for r in u if r not in core]
    require(len(core)==8 and len(extra)==4,'Common sample')
    answers = []
    for n in range(len(extra)+1):
        for add in combinations(extra,n):
            answers.append(dict(added=[r['month'] for r in add],**compare(core+list(add))))
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),sets=answers,
                      months=[(r['month'],r['label']) for r in u]))
    return finish(private_directory(out),v,{'matched.csv':u})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.folder or opt.out:
        require(opt.folder and opt.out,'Full inputs')
        rec = run(opt.folder,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    for name in FIELDS+['plan_daily','actual_daily']:
        x = [t[name]['gap'] for t in rec['sets']]
        print(name,min(x),max(x),sum(t>0 for t in x))
