"""Augment the authorized calendar with named price layers, preserving original fields."""
import argparse
from collections import defaultdict
from decimal import Decimal
from math import log
from pathlib import Path

from . import emp216 as bank,emp_calendar as cal
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,months,
                     private_directory,read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_emp216_join_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = list(dict.fromkeys([*cal.FILES,cal.OUT,*bank.FILES,bank.OUT,DOC,Path(__file__).resolve()]))
PRODUCTS = {k:s['series'] for k,s in bank.SERIES.items() if k!='L'}


def matches(matrix):
    offered = []
    groups = defaultdict(list)
    for row in matrix:
        for pair,(l,r) in PLAN['pairs'].items():
            if not row[l] or not row[r]:
                continue
            x,y = Decimal(row[l]),Decimal(row[r])
            require(min(x,y)>0,'Two positive quotes')
            low,high = None,None
            if pair=='battery_industrial_atk' and all(row[v] for v in ('H','Q','P','K')):
                low = Decimal(row['H'])-Decimal(row['Q'])
                high = Decimal(row['P'])-Decimal(row['K'])
                require(low<=x-y<=high,'Printed grade bands')
            item = dict(pair=pair,day=row['day'],excel_row=row['excel_row'],
                        left=l,right=r,difference=bank.text(x-y),log_ratio=log(float(x/y)),
                        low=bank.text(low),high=bank.text(high))
            offered.append(item)
            groups[pair,row['day'][:7]].append(item)
    return offered,groups


def average(g,key):
    if not g or any(str(x[key])=='' for x in g):
        return ''
    return bank.text(sum(Decimal(str(row[key])) for row in g)/len(g))


def supplement(prior,table,groups):
    old = {q['month']:q for q in prior}
    require(list(old)==cal.MONTHS and len(prior)==len(old)==78 and
            len(prior[0])==PLAN['original_width'],'Original calendar')
    slots = {(q['month'],q['column']):q for q in table}
    require(len(slots)==len(table)==len(bank.DATES)*len(bank.SERIES),'All slots')
    result = []
    for t in months(*PLAN['span']):
        x = dict.fromkeys(prior[0],'')
        x.update(old.get(t,dict(month=t,role='supplement_only')))
        x['has_base_calendar'] = int(t in old)
        for k,name in PRODUCTS.items():
            rec = slots[t,k]
            require(rec['unit']=='元/吨' and rec['series']==name,'Product identity')
            for field in ('mean','last','count','last_day','partial','thin'):
                x['p216_'+name+'_'+field] = rec[field]
        for pair in PLAN['pairs']:
            g = groups.get((pair,t),[])
            key = 'p216_'+pair
            x[key+'_days'] = len(g)
            for a in (['difference','log_ratio','low','high'] if pair=='battery_industrial_atk'
                      else ['difference','log_ratio']):
                x[key+'_'+a] = average(g,a)
        result.append(x)
    require([{k:r[k] for k in prior[0]} for r in result if r['has_base_calendar']]==prior,
            'No original value replaced')
    return result


def clocks(root,matrix):
    original = cal.source(root,'clocks')
    prices = {u['day']:u for u in matrix}
    previous,tab = {},[]
    for q in original:
        now = prices.get(q['day'],{})
        row = dict(q)
        rank = int(q['rank'])
        for k in ('B','D','E','I'):
            row['p216_'+PRODUCTS[k]] = now.get(k,'')
        p = row['p216_lc_battery_wind']
        row.update(p216_basis_close='',p216_basis_settle='',p216_dp='',p216_dp_nominal='')
        if p:
            for which in ('close','settle'):
                row['p216_basis_'+which] = log(float(q[which])/float(p))
            last = previous.get(rank)
            if last is not None and last['p216_lc_battery_wind']:
                require(len(months(last['month'],q['month']))==2,'Adjacent dates')
                delta = log(float(p)/float(last['p216_lc_battery_wind']))
                row['p216_dp_nominal'] = delta
                row['p216_dp'] = delta-log(float(q['cpi'])/float(last['cpi']))
        tab.append(row)
        previous[rank] = row
    require([{k:r[k] for k in original[0]} for r in tab]==original,'Old quotes unchanged')
    return tab


def build(root,src,out):
    private_directory(out)
    v = bank.validate(read(bank.OUT))
    c = cal.validate(read(cal.OUT))
    base = rows(root/PLAN['baseline'],c['local_sha256']['calendar.csv'])
    require(read(src/'audit.json')==v,'Price bundle identity')
    table,matrix = [rows(src/k,v['local_sha256'][k]) for k in ('monthly.csv','matrix.csv')]
    paired,groups = matches(matrix)
    added = supplement(base,table,groups)
    prices = clocks(root,matrix)
    summary = {}
    for k in PLAN['pairs']:
        pairs = [r for r in paired if r['pair']==k]
        days = [int(q['p216_'+k+'_days']) for q in added]
        summary[k] = dict(days=len(pairs),first=pairs[0]['day'],last=pairs[-1]['day'],
                          matched_months=sum(n>0 for n in days),ten_days=sum(n>=10 for n in days),
                          bands=sum(r['low']!='' for r in pairs))
    info = dict(sha256_lf=fingerprints(FILES),plan=PLAN,pairs=summary,
                old_rows=len(base),old_columns=len(base[0]),augmented_rows=len(added),
                augmented_columns=len(added[0]),preserved_fields=len(base)*len(base[0]),
                unchanged_inputs=True,original_clocks=len(prices),
                clock_levels=sum(r['p216_lc_battery_wind']!='' for r in prices),
                changes=sum(r['p216_dp']!='' for r in prices),
                origin=c['local_sha256']['calendar.csv'],bundle=v['local_sha256'],
                new_joint_months=0)
    return finish(out,info,{'calendar.csv':added,'clocks.csv':prices,'pairs.csv':paired})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['augmented_rows']==259 and v['old_rows']==78
            and v['old_columns']==97 and v['preserved_fields']==7566
            and v['unchanged_inputs'] and v['new_joint_months']==0
            and v['origin']==read(cal.OUT)['local_sha256']['calendar.csv']
            and v['bundle']==read(bank.OUT)['local_sha256'],'Non-destructive join')
    require(v['augmented_columns']==235 and v['clock_levels']==v['original_clocks']==348
            and v['changes']==334 and set(v['pairs'])==set(PLAN['pairs']),'Coverage')
    for k,r in v['pairs'].items():
        require(0<r['ten_days']<=r['matched_months']<=r['days'] and
                (r['bands']==r['days'])==(k=='battery_industrial_atk'),'Paired scope')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','src','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    result = validate(build(a.root,a.src,a.out))
    if a.publish:
        write_json(OUT,result)
    else:
        require(result==read(OUT),'Reproduction')
