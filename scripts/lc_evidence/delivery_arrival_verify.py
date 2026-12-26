"""#489 verification and licensed branch export. Never pool a missing sign pair."""
import argparse
import math
import re
from pathlib import Path
from itertools import product
from collections import Counter

from . import delivery_arrival as a
from .record import (ROOT, read, require, digest, check_hashes, fingerprints, private_directory,
                     write_csv, rows, write_json)
b,rr = a.b,a.rr
FILES = [*a.FILES,Path(__file__).resolve()]


def verify_pair(t,data,base,archive,v,k,dest):
    folder = a.group(archive,t.ix,t.mode,k)
    require((folder/'index.json').exists(),'Wait for all dates')
    index = a.walk(t,data,base,archive,k,'verify' if v=='B' else 'read')
    events = index['events']
    paths = {folder/e['month']/e['attempt']/'audit.json' for e in events}
    require(paths==set(folder.rglob('audit.json')) and len(paths)==len(events),'Full trial log')
    full = {folder/e['month']/e['attempt']/'solution.npz' for e in events if e['artifact']}
    require(full==set(folder.rglob('solution.npz')),'All witnesses')
    failed = Counter()
    peaks = dict(raw=0.,scaled=0.,initial=0.,limit=0.)
    branches = []
    n = cases = 0
    minimum = None
    for event in events:
        w = folder/event['month']/event['attempt']
        r = read(w/'audit.json')
        if not event['passed']:
            failed[r.get('error','control_or_equation')]+=1
            continue
        for z in r['checks']:
            stats = z['scan']
            require(z['passed'] and a.s.d.accepted(stats,z['limit']) and
                    stats['branches']==9360 and
                    all(not (x['over'] or x['nonpositive']) for x in z['margins']),'Full constraints')
            minimum = min(stats['minimum'],minimum) if minimum is not None else stats['minimum']
            for h in ('raw','scaled','initial'):
                peaks[h] = max(peaks[h],stats[h])
            peaks['limit'] = max(peaks['limit'],z['limit'])
    for month,record in index['ledger'].items():
        if record['attempt'] is None:
            continue
        n += 1
        loc = folder/month/record['attempt']
        trial = next(e for e in events if e['month']==month and e['attempt']==record['attempt'])
        item = data[month]
        r,u = a.load(t,loc,item['amount'],2*k+1,1.,trial['previous'])
        require(r['passed'] and r['artifact']==record['artifact'],'Full-scale accepted pair')
        for d in record['dates']:
            j = int(d=='2026-03')
            point,bucket = rr.collect(t,u,dict(layer=j,opening=item['amount']))
            cases += 1
            for value in bucket:
                branches.append(dict(date=d,opening_month=month,layer=j,root_pair=k,**value))
    require(validate_rows(branches,k)==cases,'Extracted date count')
    signature = dict(ix=t.ix,mode=t.mode,pair=k,index=digest(folder/'index.json'),
                     setting=t.stamp['actual_rule'],attempts=len(events),accepted_roots=n,dates=cases,
                     with_witness=len(full),failed=dict(failed),maxima=peaks,minimum=minimum,
                     accepted_dynamic_branches=n*2*9360,rows=len(branches))
    target = private_directory(a.group(dest,t.ix,t.mode,k))
    if branches:
        write_csv(target/'states.csv',branches)
    signature['sha256'] = digest(target/'states.csv') if branches else None
    row = dict(sha256_lf=fingerprints(FILES),version=v,full_recheck=v=='B',signature=signature)
    write_json(target/'audit.json',row)
    print(t.ix,t.mode,k,v,n,cases,dict(failed),peaks,flush=True)


def compare(base,archive,key,number):
    result,hashes = [],[]
    folder = a.group(archive,*key,number)
    for v in 'AB':
        path = a.group(base/('首月复核'+v),*key,number)
        r = read(path/'audit.json')
        check_hashes(r,FILES)
        z = r['signature']
        require(r['version']==v and r['full_recheck']==(v=='B') and
                (z['ix'],z['mode'],z['pair'])==(*key,number) and
                z['index']==digest(folder/'index.json') and
                (not z['rows'] or digest(path/'states.csv')==z['sha256']),'Verified replica')
        hashes.append(digest(path/'audit.json'))
        result.append(z)
    require(result[0]==result[1] and hashes[0]!=hashes[1],'Independent residual check')
    return dict(**result[0],replicas=hashes)


def keys():
    return list(product(b.P['timings'],b.P['positions']))


def fingerprint(h):
    return isinstance(h,str) and bool(re.fullmatch('[0-9a-f]{64}',h))


def validate_rows(data,k):
    require(k in range(8),'Known root pair')
    seen = {}
    for row in data:
        d = row['date']
        require(d in b.DATES+a.tail.DATES and int(row['root_pair'])==k and
                int(row['layer'])==int(d=='2026-03'),'Correct date, transition and root branch')
        seen.setdefault(d,[]).append((int(row['parent']),int(row['branch'])))
    for d,index in seen.items():
        require(index==list(product(range(8 if d=='2026-03' else 1),range(8))),
                'Unique, complete and ordered branches')
    require(('2026-02' in seen)==('2026-03' in seen),'Common measured December balance')
    return len(seen)


def validate(r=None):
    if r is None:
        r = read(a.OUT)
    check_hashes(r,FILES)
    require(r['id']==489 and [(s['ix'],s['mode'],s['pair']) for s in r['cases']]
            ==[(*p,k) for p in keys() for k in range(8)],'No missing rule')
    for z in r['cases']:
        n = z['accepted_roots']
        require(all(type(q) is int and q>=0 for q in
                    [n,z['attempts'],z['dates'],z['rows'],z['accepted_dynamic_branches'],
                     z['with_witness'],*z['failed'].values()]) and
                set(z['maxima'])=={'limit','initial','raw','scaled'} and
                all(math.isfinite(h) and h>=0. for h in z['maxima'].values()) and
                len(z['replicas'])==2 and
                all(fingerprint(h) for h in [z['index'],z['setting'],*z['replicas']]) and
                (z['sha256'] is None if not n else fingerprint(z['sha256'])) and
                0<=n<=26<=z['attempts']<=78 and n<=z['dates']<=n+1 and
                z['attempts']-sum(z['failed'].values())>=n and
                z['attempts']-sum(z['failed'].values())<=z['with_witness']<=z['attempts'] and
                z['accepted_dynamic_branches']==n*2*9360 and
                z['rows']==8*z['dates']+56*(z['dates']-n) and
                (n==0 or (math.isfinite(z['minimum']) and z['minimum']>0.)) and
                max(z['maxima'].values())<=1.e-8 and z['maxima']['initial']<=1.e-11 and
                len(set(z['replicas']))==2 and (not n or len(z['sha256'])==64),
                'Accounting and original tolerance')
    for name in ('attempts','accepted_roots','accepted_dynamic_branches','dates','rows'):
        require(r['totals'][name]==sum(z[name] for z in r['cases']),'Correct totals')
    return r


def certify(base,archive,public):
    cases = [compare(base,archive,k,j) for k in keys() for j in range(8)]
    totals = {h:sum(z[h] for z in cases)
              for h in ('attempts','accepted_roots','accepted_dynamic_branches','dates','rows')}
    summary = validate(dict(id=489,sha256_lf=fingerprints(FILES),cases=cases,totals=totals))
    if public:
        write_json(a.OUT,summary)
    require(summary==validate(),'Identical published reference')
    print(totals)


def observations(base,version,ix,mode,report=None):
    """One list per date at complete support. Keep records of incomplete dates separately."""
    from collections import defaultdict
    if report is None:
        report = validate()
    bydate = defaultdict(list)
    for k in range(8):
        folder = a.group(base/('首月复核'+version),ix,mode,k)
        i = read(folder/'audit.json')
        check_hashes(i,FILES)
        r = next(z for z in report['cases'] if (z['ix'],z['mode'],z['pair'])==(ix,mode,k))
        require({h:v for h,v in r.items() if h!='replicas'}==i['signature'] and
                digest(folder/'audit.json')==r['replicas']['AB'.index(version)],'Same receipts')
        if r['rows']:
            data = rows(folder/'states.csv',r['sha256'])
            require(len(data)==r['rows'] and validate_rows(data,k)==r['dates'],'Count of dates')
            for row in data:
                d = row['date']
                width = 8 if d=='2026-03' else 1
                row['parent'] = int(row['parent'])+width*k
                bydate[d].append(row)
    good,bad = {},{}
    for date in b.DATES+a.tail.DATES:
        full = bydate[date]
        size = 512 if date=='2026-03' else 64
        require(len(full)<=size,'No duplicated histories')
        if len(full)==size:
            require([(r['parent'],int(r['branch'])) for r in full]==list(product(range(size//8),range(8))),
                    'Equal parent support')
            good[date] = full
        else:
            bad[date] = size-len(full)
    return good,bad


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('study','base','archive'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--ix',type=int,choices=b.P['timings'])
    p.add_argument('--mode',choices=b.P['positions'])
    p.add_argument('--pair',type=int,nargs='+',choices=range(8))
    p.add_argument('--public',action='store_true')
    x = p.parse_args()
    if x.study:
        require(not x.public,'First verify both archives')
        for v in 'AB':
            tree,dataset = a.setup(x.study,x.base,v,x.ix,x.mode)
            for number in x.pair:
                verify_pair(tree,dataset,x.base,x.archive,v,number,x.base/('首月复核'+v))
    elif x.base:
        certify(x.base,x.archive,x.public)
    else:
        print(validate()['totals'])
