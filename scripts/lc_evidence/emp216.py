"""Deduplicated day and month panels for the local 216 price bundle."""
import argparse
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,months,private_directory,
                     read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp216_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = [DOC,Path(__file__).resolve()]
SERIES = PLAN['series']
DATES = months(*PLAN['period'])


def source(folder):
    items = {m['sha256']:m for m in PLAN['files']}
    picked = {}
    for path in folder.iterdir():
        if path.is_file() and not path.name.startswith('~$'):
            data = items.get(digest(path))
            if data:
                require(path.stat().st_size==data['bytes'] and path.suffix.lower()==data['format']
                        and data['role'] not in picked,'Source identity')
                picked[data['role']] = path
    require(set(picked)=={m['role'] for m in items.values()},'Use the original local 216 bundle')
    return picked


def text(v):
    return format(v,'f') if v is not None else ''


def scale(v,unit):
    require(type(v) in (float,int) and unit in PLAN['units'],'Raw number/unit')
    d = Decimal(str(v))
    require(d.is_finite() and d>0,'Invalid quote')
    return d*PLAN['units'][unit]


def units(key):
    return '元' if SERIES[key]['unit']=='元' else '元/吨'


def verify(a,b):
    require(len(a)==len(b)==5311 and all(len(x)==23 for x in a)
            and all(len(x)==24 for x in b),'Workbook dimensions')
    require(not any(a[-2]) and not any(b[-2]) and all(type(x[0])==str and not any(x[1:])
            for x in (a[-1],b[-1])),'Two nonobservational footer rows')
    for x,y in zip(a[:-2],b[:-2],strict=True):
        require(tuple(x)==tuple(y[:11])+tuple(y[12:]),'Shared columns differ')
        for k,j in PLAN['duplicate'].items():
            require(y[ord(k)-65]==y[ord(j)-65],'Inconsistent repeated column')
    for k,item in SERIES.items():
        header = [v[ord(k)-65] for v in b[:4]]
        require(header==[item[f] for f in ('name','frequency','unit','source')],'Header')
    t = [r[0] for r in b[4:-2]]
    require(len(t)==PLAN['n'] and all(type(v)==datetime and v==datetime(v.year,v.month,v.day)
            for v in t) and t==sorted(set(t)) and t[0].date().isoformat()==PLAN['first']
            and t[-1].date().isoformat()==PLAN['last'],'Union calendar')
    return t


def collect(folder):
    from openpyxl import load_workbook
    inputs = source(folder)
    data = []
    for role in ('compact','expanded'):
        book = load_workbook(inputs[role],data_only=False,read_only=True,keep_links=False)
        try:
            require(len(book.worksheets)==1,'One sheet')
            data.append(list(book.active.values))
        finally:
            book.close()
    t = verify(*data)
    daily,quality,wide = [],[],[]
    counts = [0]*len(PLAN['orders'])
    midpoint = [0,0]
    for j,row in enumerate(data[1][4:-2]):
        d = t[j].date().isoformat()
        r = dict(day=d,excel_row=j+5,weekend=int(t[j].weekday()>=5))
        for key,meta in SERIES.items():
            v = row[ord(key)-65]
            r[key] = ''
            if v is None:
                continue
            val = scale(v,meta['unit'])
            r[key] = text(val)
            daily.append(dict(day=d,column=key,series=meta['series'],unit=units(key),
                              raw=text(Decimal(str(v))),value=r[key],excel_row=j+5))
        require(any(r[k] for k in SERIES),'Empty date')
        wide.append(r)
        for k,keys in enumerate(PLAN['orders']):
            if all(r[v]!='' for v in keys):
                values = [Decimal(r[v]) for v in keys]
                require(values==sorted(values),'Range inversion')
                counts[k] += 1
                if len(keys)==3 and abs(2*values[1]-values[0]-values[2])>Decimal('0.00001'):
                    midpoint[k] += 1
                    quality.append(dict(day=d,column=keys[1],reason='reported_mean_differs_from_midpoint',
                                        disposition='retain_original'))
    return daily,wide,quality,counts,midpoint


def aggregate(series,items):
    key = series
    days = [x['day'] for x in items]
    buckets = defaultdict(list)
    for x in items:
        buckets[x['day'][:7]].append(x)
    first,last = days[0][:7],days[-1][:7]
    rows = []
    for month in DATES:
        part = buckets[month]
        v = [Decimal(h['value']) for h in part]
        flag = int(month==first or month==last)
        count = len(v)
        rows.append(dict(month=month,column=key,series=SERIES[key]['series'],unit=units(key),
                         count=count,first_day=part[0]['day'] if count else '',
                         last_day=part[-1]['day'] if count else '',
                         mean=text(sum(v)/count) if count else '',last=text(v[-1]) if count else '',
                         low=text(min(v)) if count else '',high=text(max(v)) if count else '',
                         partial=flag,thin=int(count<10)))
    return rows


def summary(key,items,calendar,table):
    first = items[0]['day']
    last = items[-1]['day']
    idx = {r['day']:j for j,r in enumerate(calendar)}
    present = [r for r in table if r['count']]
    span = len(months(first[:7],last[:7]))
    return dict(column=key,series=SERIES[key]['series'],unit=units(key),first=first,last=last,
           n=len(items),weekends=sum(calendar[idx[x['day']]]['weekend'] for x in items),
           blanks_inside=idx[last]-idx[first]+1-len(items),months=len(present),
           months_missing_inside=span-len(present),thin=sum(r['thin'] for r in present),
           last_month_n=present[-1]['count'],at_least_10=sum(r['count']>=10 for r in present))


def run(folder,out):
    private_directory(out)
    d,calendar,qa,counts,midpoint = collect(folder)
    grouped = defaultdict(list)
    for r in d:
        grouped[r['column']].append(r)
    monthly,stats = [],[]
    for k in SERIES:
        tab = aggregate(k,grouped[k])
        monthly.extend(tab)
        stats.append(summary(k,grouped[k],calendar,tab))
    manifest = [dict(k=v['series'],column=k,source=v['source'],name=v['name'],
                     compact_column='' if k=='L' else chr(ord(k)-(k>'L')),
                     duplicate_expanded={'S':'U','T':'V'}.get(k,''),
                     duplicate_compact={'S':'T','T':'U'}.get(k,''),
                     raw_unit=v['unit'],unit=units(k),frequency=v['frequency'],
                     multiplier=PLAN['units'][v['unit']],kind='stock_price' if k=='L' else 'commodity')
                for k,v in SERIES.items()]
    rec = dict(sha256_lf=fingerprints(FILES),plan=PLAN,dates=len(calendar),
               weekend_dates=sum(r['weekend'] for r in calendar),
               observations=len(d),commodity=sum(1 for r in d if r['column']!='L'),
               month_rows=len(monthly),active=sum(r['count']>0 for r in monthly),
               verified_ranges=counts,different_midpoint=midpoint,coverage=stats,values_imputed=0)
    return finish(out,rec,{'daily.csv':d,'matrix.csv':calendar,'monthly.csv':monthly,
                  'quality.csv':qa,'metadata.csv':manifest,'coverage.csv':stats})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['dates']==5305 and v['weekend_dates']==49 and
            v['observations']==41276 and v['commodity']==37417 and v['values_imputed']==0
            and v['month_rows']==len(SERIES)*len(DATES)==5439 and
            [q['column'] for q in v['coverage']]==list(SERIES),'Coverage')
    require(v['verified_ranges']==[1303,1304,1069,1469,1093] and
            sum(q['n'] for q in v['coverage'])==v['observations'] and
            sum(q['months'] for q in v['coverage'])==v['active'] and
            len(v['local_sha256'])==6,'Cross checks')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--folder',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    report = validate(run(args.folder,args.out))
    print(report['observations'],report['active'],report['different_midpoint'])
    if args.publish:
        write_json(OUT,report)
    else:
        require(report==read(OUT),'Independent replay')
