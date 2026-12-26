"""#491. Paired order-size effects on physical output and growth denominators."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_book_report as rep
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     private_directory, read, require, rows, write_json)

b = rep.b
DOC = ROOT/'references/lc_evidence_delivery_denominator_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*rep.FILES, DOC, Path(__file__).resolve()]
DELAY = '2026-03'
WINDOWS = dict(ordinary=[d for d in b.DATES if d!=DELAY], early=b.DATES[:13],
               later=[d for d in b.DATES[13:] if d!=DELAY], delayed=[DELAY],
               extension=rep.t0.DATES)
EPS = 1.e-10
TOTALS = ('root_q', 'root_delivery', 'parent_q', 'child_q', 'planned',
          'child_due', 'child_delivery')
RATIOS = ('actual', 'plan')
STATS = ('change', 'numerator', 'denominator', 'log_change', 'log_numerator', 'log_denominator')


def decomposition(n0, d0, n1, d1):
    v = np.array([n0,d0,n1,d1],dtype=float)
    require(np.isfinite(v).all() and (v>0.).all(),'Positive ratio components')
    dn = n1-n0
    inverse = 1/d1-1/d0
    forward = np.array([dn/d1,n0*inverse])
    reverse = np.array([dn/d0,n1*inverse])
    change = n1/d1-n0/d0
    rep.close([forward.sum(),reverse.sum()],change)
    numerator,denominator = (forward+reverse)/2
    log_numerator = np.log(n1/n0)
    log_denominator = -np.log(d1/d0)
    log_change = np.log((n1/d1)/(n0/d0))
    rep.close(log_change,log_numerator+log_denominator)
    return dict(zip(STATS,(change,numerator,denominator,log_change,log_numerator,log_denominator),
                    strict=True))


def branch_table(table, layer):
    keys = [(str(i),str(j)) for i,j in product(range(8**layer),range(8))]
    require([(r['parent'],r['branch']) for r in table]==keys,'Complete ordered branches')
    return table


def paired(low, high, children_low, children_high, anchor_q):
    require(low['status']==high['status']=='accepted' and low['layer']==high['layer'] and
            low['balance']==high['balance'] and low['opening']==high['opening'],'Same physical opening')
    delta = float(high['initial_order'])-float(low['initial_order'])
    require(delta>EPS and anchor_q>0.,'Increased inherited order')
    depth = int(low['layer'])
    for a,c in zip(branch_table(children_low,depth),branch_table(children_high,depth),strict=True):
        out = dict(parent=int(a['parent']),branch=int(a['branch']),order_delta=delta)
        levels = []
        for meta,r in [(low,a),(high,c)]:
            p,q,plan,due,ds,delivery = [float(r[key]) for key in
                ('p_q','c_q','p_planned','c_due','c_ds','c_physical_delivery')]
            rep.close(delivery,ds+due,1.e-8)
            root = anchor_q*float(meta['root_q'])
            shipment = anchor_q*float(meta['root_delivered'])
            if depth==0:
                rep.close(root,p)
                rep.close(shipment,float(r['p_physical_delivery']))
            levels.append(np.array([root,shipment,p,q,plan,due,delivery]))
        first,last = levels
        for k,u,v in zip(TOTALS,first,last,strict=True):
            out[k+'_low'] = float(u)
            out[k+'_high'] = float(v)
            out[k+'_slope'] = float((v-u)/delta)
        p,q,g = 2,3,4
        for name, j in zip(RATIOS,(q,g),strict=True):
            out.update({name+'_'+key:float(v) for key,v in
                        decomposition(first[j],first[p],last[j],last[p]).items()})
        yield out


def aggregate(pairs):
    if not pairs:
        return dict(date_designs=0,branches=0)
    keys = [k+'_slope' for k in TOTALS]+[f'{name}_{k}' for name,k in product(RATIOS,STATS)]
    groups = defaultdict(list)
    for row in pairs:
        groups[(row['date'],row['design'])].append(row)
    per_date = np.array([[np.mean([row[k] for row in table]) for k in keys]
                        for table in groups.values()])
    q = np.array([[row[k] for k in keys] for row in pairs])
    result = dict(date_designs=len(groups),months=len({row['date'] for row in pairs}),
                  branches=len(pairs))
    low,high = per_date.min(0).round(7),per_date.max(0).round(7)
    result['date_design_range'] = {k:[float(a),float(c)]
                                   for k,a,c in zip(keys,low,high,strict=True)}
    result['date_design_mean'] = dict(zip(keys,per_date.mean(0).round(7).tolist(),strict=True))
    result['direction'] = {k:[int((q[:,i]<-EPS).sum()),int((abs(q[:,i])<=EPS).sum()),
                              int((q[:,i]>EPS).sum())] for i,k in enumerate(keys)}
    for name in RATIOS:
        x,n,d,ln,ld = q[:,[keys.index(name+'_'+k) for k in
                           ('change','numerator','denominator','log_numerator','log_denominator')]].T
        den = abs(n)+abs(d)
        ok = den>EPS
        near = abs(x)<=EPS
        result[name] = dict(denominator_dominates=int((abs(d)>abs(n)+EPS).sum()),
                           log_denominator_dominates=int((abs(ld)>abs(ln)+EPS).sum()),
                           same_direction=int(((x*d>0.)&~near&(abs(d)>EPS)).sum()),
                           small_change=int(near.sum()), near_cancellation=int(
                               (ok&(abs(x)<=.01*den)).sum()),share_count=int(ok.sum()),
                           median_abs_share=round(float(np.median(abs(d[ok])/den[ok])),7)
                           if ok.any() else None)
    return result


def collect(base,version,depths):
    result,coverage,source = [],{},{}
    full = depths==b.P['depths']
    for scope,suffix in [('book',''),('tail','后段')]:
        archive,ledger = base/('交付树'+suffix+'A'),base/('交付复核'+suffix+version)
        dates = rep.SOURCES[scope].DATES
        registered = rep.validate(scope) if full else None
        for ix,mode,depth in rep.designs(depths):
            sig,(_,grid,branches) = rep.record(ledger,archive,ix,mode,depth)
            require(sig['scope']==scope,'Ledger scope')
            if full:
                require({k:v for k,v in sig.items() if k!='sha256_lf'} in registered['cases'],
                        'Certified branch archive')
            name = sig['name']
            table = mapped([dict(row,key=(row['date'],int(row['shift']))) for row in grid],'key')
            require(set(table)==set(product(dates,b.P['offsets'])),'Complete status grid')
            children = defaultdict(list)
            for row in branches:
                children[row['date'],int(row['shift'])].append(row)
            require(set(children)=={k for k,r in table.items() if r['status']=='accepted'},
                    'All accepted branch sets')
            anchor = []
            for (date,shift), items in children.items():
                row = table[date,shift]
                require(int(row['layer'])==int(date==DELAY),'One delayed scoring month')
                if date!=DELAY:
                    anchor.append(float(items[0]['p_q'])/float(row['root_q']))
            require(anchor,'Physical root scale witness')
            rep.close(anchor,anchor[0])
            source[scope+'_'+name] = dict(index=sig['index'], **sig['local_sha256'])
            for w, months in WINDOWS.items():
                relevant = [dt for dt in months if dt in dates]
                if not relevant:
                    continue
                counts = dict(expected=len(relevant), paired=0, failed=0, blocked=0,
                              status={str(s):dict(accepted=0,failed=0,blocked=0) for s in b.P['offsets']})
                for date in relevant:
                    for shift in b.P['offsets']:
                        counts['status'][str(shift)][table[date,shift]['status']] += 1
                    low,high = (table[date,s] for s in (-1,1))
                    status = {low['status'],high['status']}
                    if status=={'accepted'}:
                        require(table[date,0]['status']=='accepted','Accepted common baseline')
                        counts['paired'] += 1
                        if w!='ordinary':
                            result.extend(dict(date=date,design=name,depth=depth,**r)
                                          for r in paired(low,high,children[date,-1],children[date,1],anchor[0]))
                    else:
                        counts['blocked' if 'blocked' in status else 'failed'] += 1
                coverage[name+'_'+w] = counts
    return result,coverage,source


def validate(result):
    full = result['depths']==b.P['depths']
    check_hashes(result,[*FILES,b.OUT,rep.t0.OUT] if full else FILES)
    require(result['id']==P['id'] and set(result['local_sha256'])=={'pairs.csv'},
            'Paired result')
    groups = [rep.tag(*k) for k in rep.designs(result['depths'])]
    cov = result['coverage']
    require(set(cov)=={g+'_'+w for g,w in product(groups,WINDOWS)},'Full paired grid')
    for key, counts in cov.items():
        w = key.rsplit('_',1)[-1]
        n = counts['expected']
        require(n==len(WINDOWS[w])==sum(counts[k] for k in ['paired','failed','blocked'])
                and all(sum(v.values())==n for v in counts['status'].values()),'Pair denominator')
    require(set(result['summary'])=={f'd{d}' for d in result['depths']}|({'both'} if full else set()),
            'Complete horizons')
    for label, views in result['summary'].items():
        require(set(views)==set(WINDOWS),'Registered periods')
        selected = [g for g in groups if label=='both' or g.endswith('_'+label)]
        for w,r in views.items():
            n = sum(cov[g+'_'+w]['paired'] for g in selected)
            require(r['date_designs']==n and r['branches']==n*(64 if w=='delayed' else 8),
                    'Pair counts match ledger')
            if n:
                require(all(sum(d)==r['branches'] for d in r['direction'].values()),'Sign counts')
    return result


def build(base,version,dest,depths):
    require(depths in ([4],[5],b.P['depths']),'Registered horizons')
    private_directory(dest)
    pair,coverage,source = collect(base,version,depths)
    windows = {f'd{d}':[r for r in pair if r['depth']==d] for d in depths}
    full = depths==b.P['depths']
    if full:
        windows['both'] = pair
    summary = {label:{w:aggregate([r for r in p if r['date'] in WINDOWS[w]]) for w in WINDOWS}
               for label,p in windows.items()}
    result = dict(id=P['id'],depths=depths,coverage=coverage,summary=summary,source=source,
                  sha256_lf=fingerprints([*FILES,b.OUT,rep.t0.OUT] if full else FILES))
    validate(finish(dest,result,{'pairs.csv':pair}))
    write_json(dest/'replica.json',dict(version=version, audit=digest(dest/'audit.json')))
    print('matched',len(pair),{case:{w:r['date_designs'] for w,r in z.items()} for case,z in summary.items()})


def certify(a,b0,public):
    require(a.resolve()!=b0.resolve(),'Independent paths')
    results = []
    for v,d in [('A',a),('B',b0)]:
        r = validate(read(d/'audit.json'))
        require(read(d/'replica.json')==dict(version=v,audit=digest(d/'audit.json')) and
                digest(d/'pairs.csv')==r['local_sha256']['pairs.csv'],'Paired table witness')
        results.append(r)
    result = results[0]
    require(result==results[1],'Independent tables differ')
    if public:
        require(result['depths']==b.P['depths'],'Both complete horizons required')
        write_json(OUT,result)
    print('identical A/B paired tables',result['depths'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--version',choices=('A','B'))
    p.add_argument('--depths',type=int,nargs='+',default=b.P['depths'])
    p.add_argument('--compare',type=Path,nargs=2)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    if args.compare:
        certify(*args.compare,args.public)
    elif args.base:
        require(not args.public,'Compare both private replicas first')
        build(args.base,args.version,args.dest,args.depths)
    else:
        require(not args.public,'Compare both private replicas first')
        print(validate(read(OUT))['depths'])
