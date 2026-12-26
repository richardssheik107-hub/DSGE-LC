"""Closed-parent audits, no restarts on validation; releases contain no dated levels."""
import argparse
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_closure_solve as sol
from .record import (read, require, write_json, digest, fingerprints, check_hashes,
                     private_directory, rows, finish)

a,b,c,r,rr,op = sol.a,sol.b,sol.c,sol.r,sol.rr,sol.op
FILES = [*sol.FILES, a.OUT, op.OUT, Path(__file__).resolve()]
D = sol.H
W = 16*16*(8**D-1)//7
EPS = sol.EPS
CAUSES = {'accepted','missing_pair','solver_failed','verification_failed',
          'prior_condition','future_condition'}


def path(base,version,ix,mode):
    return b.group(base/('先决复核'+version),ix,mode,D)


def positive(base,ix,mode):
    result = []
    for depth in (2,4):
        file = b.group(base/'先决正控A',ix,mode,depth)/'positive.json'
        note = read(file)
        check_hashes(note,sol.FILES)
        require((note['ix'],note['mode'],note['depth'])==(ix,mode,depth) and
                note['start']>EPS and note['steps']>0 and
                max(abs(note[k]) for k in ('known','limit','controls','policy'))<=EPS,
                'Certified complete positive controls')
        result.append(dict(depth=depth,reference=note['artifact'],receipt=digest(file),
                           **{k:note[k] for k in ('known','limit','policy','controls','steps')}))
    return result


def extract(t,item,month,x,v):
    bydate = {d:[] for d in item['dates']}
    for pair in range(8):
        t.s = x[0][pair].copy()
        part = [u[pair*8**j:(pair+1)*8**j] for j,u in enumerate(v)]
        for date in item['dates']:
            layer = int(date=='2026-03')
            _,bucket = rr.collect(t,part,dict(layer=layer,opening=item['amount']))
            for row in bucket:
                row['parent'] += pair*8**layer
                bydate[date].append(dict(date=date,opening_month=month,layer=layer,root_pair=pair,**row))
    return [row for g in bydate.values() for row in g]


def build(study,base,archive,version,ix,mode):
    dest = path(base,version,ix,mode)
    control = positive(base,ix,mode)
    original = next(k for k in op.validate()['results'] if (k['ix'],k['mode'])==(ix,mode))
    idx = b.group(archive,ix,mode,D)/'index.json'
    initial = digest(idx)
    events,branches,metrics,shifts,before = [],[],[],[],[]
    count = Counter()
    dates,success = {},0
    action = 'read' if version=='A' else 'verify'
    for t,month,item,note,x,v in sol.stream(study,base,archive,version,ix,mode,action):
        require(note['cause'] in CAUSES and note['origin']==control[0]['reference']==control[1]['reference'],
                'All attempts and origins')
        count[note['cause']] += 1
        if note['inputs'] is not None:
            before.append(note['before'])
        witness = dict(opening=month,cause=note['cause'],passed=int(note['passed']),
                       steps=max(0,len(note['trace'])-1),artifact=note.get('artifact'))
        for d in item['dates']:
            require(d not in dates,'One observation per month')
            dates[d] = note['passed']
        delta = [None]*4
        local = {}
        if note['passed']:
            success += 1
            require(note['check']['scan']['branches']==W,'All raw and projected constraints')
            z = note['check']
            p = z['prior']
            local = dict(raw=z['scan']['raw'],scaled=z['scan']['scaled'],initial=z['scan']['initial'],
                         dynamic=z['limit'],closure=z['metrics']['limit'],
                         prior=max(abs(p['plan']),p['kkt'],p['all_owners']))
            require(max(local.values())<=EPS,'Finite tolerance')
            metrics.append(local)
            prev = a.root(t,item['amount'],1,1.)
            delta = (x[0][0,c.SUB]-prev[c.SUB]).tolist()
            shifts.append((np.array(delta)/[t.m.c0.q,t.m.c0.q,t.m.c0.spot,t.m.c0.q]).tolist())
            branches.extend(extract(t,item,month,x,v))
        events.append(dict(**witness,**dict(zip(('hI','hD','quote','plan'),delta,strict=True)),
                           **{k:local.get(k) for k in ('raw','scaled','initial','dynamic','closure','prior')}))
    require(len(events)==26 and digest(idx)==initial and set(dates)==set(b.DATES+a.tail.DATES),
            'Private date ledger')
    old = op.summarize(before)
    require(all(original[k]==val for k,val in old.items()),'Same open roots as #493')
    peaks = {k:max(float(u[k]) for u in metrics) for k in metrics[0]} if metrics else {}
    # Suppress shifts for small cohorts; zero-band is the pre-existing solver tolerance.
    shifts_count = {}
    if success>=6:
        for k,z in zip(('hI','hD','quote','plan'),np.array(shifts).T,strict=True):
            shifts_count[k] = [int(sum(z<-EPS)),int(sum(abs(z)<=EPS)),int(sum(z>EPS))]
    tables = {'events.csv':events}
    if branches:
        tables['states.csv'] = branches
    report = dict(ix=ix,mode=mode,positive=control,index=initial,attempts=26,causes=dict(count),
                  maxima=peaks,shift_signs=shifts_count,solved=success,branches=success*W,
                  dates=sum(dates.values()),rows=len(branches),sha256_lf=fingerprints(FILES))
    finish(private_directory(dest),report,tables)
    write_json(dest/'replica.json',dict(version=version,audit=digest(dest/'audit.json')))
    print(ix,mode,version,dict(count),peaks,flush=True)


def read_version(base,version,ix,mode):
    p = path(base,version,ix,mode)
    note = read(p/'audit.json')
    require(read(p/'replica.json')==dict(version=version,audit=digest(p/'audit.json')),
            'Replica provenance')
    check_hashes(note,FILES)
    require((note['ix'],note['mode'])==(ix,mode) and
            set(note['local_sha256'])==({'events.csv','states.csv'} if note['solved'] else {'events.csv'}),
            'Same design and tables')
    for k,h in note['local_sha256'].items():
        require(digest(p/k)==h,'Stored records')
    return note


def validate(report=None):
    if report is None:
        report = read(c.OUT)
    check_hashes(report,FILES)
    require(report['id']==495 and len(report['cases'])==4 and report['scope']=='partial_slack',
            'Four rules, partial preceding conditions only')
    for z,(ix,mode) in zip(report['cases'],r.keys(),strict=True):
        g = z['causes']
        n,d = z['solved'],z['dates']
        require((z['ix'],z['mode'])==(ix,mode) and set(g)<=CAUSES and
                all(type(k) is int and k>=0 for k in g.values()) and
                sum(g.values())==z['attempts']==26 and n==g.get('accepted',0) and
                n<=d<=n+1 and d<=27 and z['branches']==W*n and
                z['rows']==64*d+448*(d-n) and r.fingerprint(z['index']) and
                set(z['local_sha256'])==({'events.csv','states.csv'} if n else {'events.csv'}) and
                all(r.fingerprint(h) for h in z['local_sha256'].values()),'All including failures')
        require(set(z['maxima'])==({'raw','scaled','initial','dynamic','closure','prior'} if n else set())
                and all(math.isfinite(u) and 0<=u<=EPS for u in z['maxima'].values()),
                'Every accepted rule meets both direct and projected conditions')
        require([p['depth'] for p in z['positive']]==[2,4] and
                all(r.fingerprint(p['receipt']) and r.fingerprint(p['reference']) and
                    p['steps']>0 and all(0<=p[k]<=EPS for k in ('known','limit','policy','controls'))
                    for p in z['positive']),'Known interior and constrained cases')
        require(set(z['shift_signs'])==({'hI','hD','quote','plan'} if n>=6 else set()) and
                all(len(y)==3 and min(y)>=0 and sum(y)==n for y in z['shift_signs'].values()),
                'All supported sign counts')
    return report


def certify(base,archive,publish=False):
    cases = []
    for key in r.keys():
        A,B = [read_version(base,v,*key) for v in 'AB']
        require(A==B and A['index']==digest(b.group(archive,*key,D)/'index.json') and
                A['positive']==positive(base,*key),'Dual replay and frozen controls')
        cases.append({k:v for k,v in A.items() if k!='sha256_lf'})
    report = validate(dict(id=495,scope='partial_slack',sha256_lf=fingerprints(FILES),cases=cases))
    if publish:
        write_json(c.OUT,report)
    if c.OUT.is_file():
        require(report==validate(),'Unchanged aggregate')
    return report


def observations(base,version,ix,mode):
    cert = next(k for k in validate()['cases'] if (k['ix'],k['mode'])==(ix,mode))
    z = read_version(base,version,ix,mode)
    require({k:v for k,v in z.items() if k!='sha256_lf'}==cert,'Match signed design')
    root = path(base,version,ix,mode)
    data = rows(root/'states.csv',cert['local_sha256']['states.csv']) if cert['rows'] else []
    require(len(data)==cert['rows'],'Signed branch count')
    good,bad = {},{}
    for d in b.DATES+a.tail.DATES:
        group = [k for k in data if k['date']==d]
        width = 8 if d=='2026-03' else 1
        if group:
            require([(int(k['parent']),int(k['branch'])) for k in group]==
                    list(product(range(8*width),range(8))) and
                    all(int(k['root_pair'])==int(k['parent'])//width for k in group),
                    'No incomplete families')
            for row in group:
                row['parent'] = int(row['parent'])
            good[d] = group
        else:
            bad[d] = 64*width
    require(len(good)==cert['dates'] and ('2026-02' in good)==('2026-03' in good),
            'All accepted dates and December overlap')
    return good,bad


def families(study,base,archive,version,source):
    """Verified per-balance data for separate necessary-condition checks."""
    require(source in (489,495),'Root source')
    signed = r.validate()
    if source==495:
        cert = validate()
    for ix,mode in r.keys():
        t,info,src,indices,stamp = sol.inputs(study,base,version,ix,mode)
        if source==495:
            item = next(z for z in cert['cases'] if (z['ix'],z['mode'])==(ix,mode))
            where = b.group(archive,ix,mode,D)
            require(item['index']==digest(where/'index.json'),'Sealed archive')
            ledger = {k['month']:k for k in read(where/'index.json')['events']}
            require(set(ledger)==set(info),'Full index')
        else:
            require(r.validate()==signed,'Unchanged signed roots')
        for month,point in sorted(info.items()):
            if source==489:
                z = op.signed_roots(t,src,month,point,indices)
                if z is None:
                    yield t,month,None,None,'missing_pair'
                    continue
                x,u = z
            else:
                entry = ledger[month]
                p = where/month
                require(entry['audit']==digest(p/'audit.json') and entry['dates']==point['dates'],
                        'Audited opening source')
                note = read(p/'audit.json')
                require({k:note[k] for k in stamp}==stamp and note['month']==month and
                        note['passed']==entry['passed'] and note['cause']==entry['cause'],
                        'Unaltered trial')
                if not entry['passed']:
                    yield t,month,None,None,entry['cause']
                    continue
                require(entry['artifact']==note['artifact']==digest(p/'solution.npz'),'Witness')
                with np.load(p/'solution.npz',allow_pickle=False) as raw:
                    x = c.twins(raw['x0'],t)
                    u = np.repeat(raw['v0'],2,axis=0)
                require(op.necessary(t,x,u)==note['check']['prior'],'Audited common decisions')
            actual,_ = sol.all_signs(t,point['amount'],x[1::2])
            rr.close(x,actual,1.e-12)
            yield t,month,x,u


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','study','archive'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--version',choices=('A','B'))
    cli.add_argument('--ix',type=int,choices=b.P['timings'])
    cli.add_argument('--mode',choices=b.P['positions'])
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    if args.version:
        require(not args.public and args.study and args.base and args.archive,'Separate replay')
        build(args.study,args.base,args.archive,args.version,args.ix,args.mode)
    elif args.base:
        print([z['causes'] for z in certify(args.base,args.archive,args.public)['cases']])
    else:
        require(not args.public,'No blind publishing')
        print([z['causes'] for z in validate()['cases']])
