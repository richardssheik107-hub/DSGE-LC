"""#470. Can an omitted constant or proportional stock explain the coverage shortfall?"""
import argparse
import calendar
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_coverage_level as src
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_inventory_offset_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*src.FILES,src.OUT,DOC,Path(__file__).resolve()]
T = P['tolerance_tonnes']
TESTS = ['tonnes','months','days','plus_months','plus_days','nondecreasing']


def plane(left,right,fast,slow,offset=True):
    """Eliminate A from max(0, max(left-fast*k)) <= min(right-slow*k)."""
    if offset:
        lhs = np.r_[left,0.]
        rates = np.r_[fast,0.]
        coef = slow[None,:]-rates[:,None]
        bound = right[None,:]-lhs[:,None]
    else:
        coef = np.r_[-fast,slow]
        bound = np.r_[-left,right]
    pos = coef>0.
    neg = coef<0.
    lo = max(0.,float(np.max((bound[neg]+T)/coef[neg],initial=-np.inf)))
    hi = float(np.min((bound[pos]+T)/coef[pos],initial=np.inf))
    feasible = bool((bound[coef==0.]>=-T).all() and lo<=hi)
    # Independent feasibility check on the uneliminated constraints, scaled in tonnes.
    A = np.vstack([np.column_stack([-np.ones(len(left)),-fast]),
                   np.column_stack([np.ones(len(left)),slow])])
    result = linprog([0.,0.],A_ub=A,b_ub=np.r_[-left,right],
                     bounds=[(0.,None) if offset else (0.,0.),(0.,None)],method='highs')
    require(result.status in (0,2) and result.success==feasible,'Elimination and direct LP')
    if feasible:
        require(np.max(A@result.x-np.r_[-left,right])<T,'Numerically feasible level')
    return feasible


def linked_variation(low,high,linked):
    """Distances between successive optimal level intervals, restarting at missing months."""
    require(len(linked)==len(low)-1 and min(high-low)>=-T,'Monthly stock intervals')
    a,b = low[0],high[0]
    current = a
    variation = decline = 0.
    for keep,x,y in zip(linked,low[1:],high[1:],strict=True):
        if not keep:
            a,b,current = x,y,x
            continue
        decline += max(current-y,0.)
        current = min(max(x,current),y)
        if x>b:
            variation += x-b
            a = b = x
        elif y<a:
            variation += a-y
            a = b = y
        else:
            a,b = max(a,x),min(b,y)
    return np.array([variation,decline])


def verify_path(low,high,linked,target):
    n = len(low)
    z = np.diff(np.eye(n),axis=0)[linked]
    k = len(z)
    require(k>0,'At least one adjacent change')
    for i,design in enumerate([np.vstack([z,-z]),-z]):
        slack = np.tile(np.eye(k),(len(design)//k,1))
        result = linprog(np.r_[np.zeros(n),np.ones(k)],
                   A_ub=np.column_stack([design,-slack]),b_ub=np.zeros(len(design)),
                   bounds=[*zip(low,high,strict=True),*([(0.,None)]*k)],method='highs')
        require(result.success and abs(result.fun-target[i])<=T,'Independent variation bound')
        change = z@result.x[:n]
        exact = (abs(change) if i==0 else np.maximum(-change,0.)).sum()
        require(abs(exact-target[i])<=T,'Attained turnover lower bound')


def screen(items,cap,broad):
    def bounds(item):
        I,q = float(item['inventory']),float(item['output'])
        if not broad:
            return I,I,q,q
        b,h,p = (float(item[key]) for key in ['other','half','original'])
        return min(I,b),max(I,b),min(q-h,p-1.5),max(q+h,p+1.5)
    i0,i1,q0,q1 = np.array([bounds(item) for item in items]).T
    require(min(q0)>0. and min(i0)>0. and cap>0.,'Positive physical range')
    dates = [tuple(map(int,item['month'].split('-'))) for item in items]
    count = np.array([calendar.monthrange(y,m)[1] for y,m in dates])
    offset = np.diff([y*12+m for y,m in dates])
    require(offset.min()>0,'Unique dates')
    linked = offset==1
    left = i0-cap*q1
    right = i1
    low = np.maximum(left,0.)
    # There is no positive lower restriction on the modeled contribution here.
    flat = bool(max(low)<=min(right)+T)
    monotone = bool(np.max(np.maximum.accumulate(low)-right)<=T)
    raw = dict(tonnes=flat,months=plane(left,right,q1,q0,False),
               days=plane(left,right,q1/count,q0/count,False),
               plus_months=plane(left,right,q1,q0),plus_days=plane(left,right,q1/count,q0/count),
               nondecreasing=monotone)
    require((not flat or monotone) and
            all(not (flat or raw[k]) or raw['plus_'+k] for k in ('months','days')),'Nested hypotheses')
    travel = linked_variation(low,right,linked)
    verify_path(low,right,linked,travel)
    den = q1[1:][linked].sum()
    return dict(n=len(items),links=int(linked.sum()),**raw,minimum_tonnes=float(travel[0]),
                minimum_fall=float(travel[1]),upper_output=float(den),
                variation=float(travel[0]/den),depletion=float(travel[1]/den))


def dates_used(item,broad):
    dates = {item['month']}
    if broad and item['survey']=='smm':
        dates.add(item['published_or_right'][:7])
    return dates


def summarize(items,cap,broad,tag,ledger):
    base = screen(items,cap,broad)
    ledger.append(dict(**tag,omitted='',**base))
    dependencies = [dates_used(k,broad) for k in items]
    repeats = []
    for t in sorted(set.union(*dependencies)):
        subset = [r for r,group in zip(items,dependencies,strict=True) if t not in group]
        row = screen(subset,cap,broad)
        ledger.append(dict(**tag,omitted=t,**row))
        repeats.append(row)
    return dict(n=base['n'],links=base['links'],omissions=len(repeats),
           possible=[base[k] for k in TESTS],
           possible_removed=[sum(int(r[k]) for r in repeats) for k in TESTS],
           floor_per_mille=[int(np.floor(base[k]*1000.)) for k in ['variation','depletion']])

def run(study,version):
    ref = src.validate(read(src.OUT))
    folder = study/'实据校核_20261225'/('库存月数'+version)
    def obtain(key):
        return rows(folder/key,ref['local_sha256'][key])
    levels = obtain('levels.csv')
    support = obtain('support.csv')
    require(len(levels)==34 and len(support)==14,'Complete approved tables')
    groups,ledger = {},[]
    for key in src.GROUPS:
        selected = [row for row in support if key=='all' or int(row['dynamic'])==1]
        require(len(selected)==ref['groups'][key]['count'],'Every frozen layer')
        cap = max(float(d['upper']) for d in selected)
        groups[key] = {}
        for window,survey in src.MATCH:
            selected = [r for r in levels if r['survey']==survey
                        and (window=='long' or r['month'] in src.PAIRED)]
            require([r['month'] for r in selected]==(src.PAIRED if window=='paired' else src.DATES),
                    'No imputation or skipped dates')
            for scope in ['matched','band']:
                tag = dict(group=key,window=window,survey=survey,scope=scope)
                groups[key]['_'.join((window,survey,scope))] = summarize(
                    selected,cap,scope=='band',tag,ledger)
    return dict(sha256_lf=fingerprints(FILES),hypotheses=TESTS,groups=groups,
                checks=len(ledger)),{'tests.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    src.validate(read(src.OUT))
    keys = ['_'.join((w,s,a)) for w,s in src.MATCH for a in ['matched','band']]
    require(report['hypotheses']==TESTS and list(report['groups'])==list(src.GROUPS),'All hypotheses')
    size = 0
    for key,rows_ in report['groups'].items():
        require(list(rows_)==keys,'All sources')
        for k,v in rows_.items():
            n = 22 if k.startswith('long') else 12
            require(v['n']==n and v['links']==n-2 and n<=v['omissions']<=n+2
                    and len(v['possible_removed'])==len(v['possible'])==len(TESTS) and
                    all(0<=a<=v['omissions'] for a in v['possible_removed']) and
                    all(type(a) is bool for a in v['possible']),'Same linked changes')
            size += v['omissions']+1
            a,b = v['floor_per_mille']
            require(a>=b>=0 and (not v['possible'][-1] or b==0),'Nonnegative minima')
            for other in [rows_[k.replace('matched','band')],report['groups']['all'][k]]:
                require(all(not yes or loose for yes,loose in zip(v['possible'],other['possible'],strict=True))
                        and np.all(np.array(v['floor_per_mille'])>=other['floor_per_mille']),
                        'Relaxation cannot worsen a lower bound')
    require(report['checks']==size,'All removals')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private measurements')
    result,tables = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
