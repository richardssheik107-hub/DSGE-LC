"""#480 and #483. Rebuild each chain manifest from dated sources and retained decisions.
A verifies the complete provenance and branch balances. B also recomputes every
saved tree from the raw conditional equations, including the expanded support.
"""
import argparse
import hashlib
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_tail as t0
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

b = t0.b
SOURCES = {'book':b,'tail':t0}
FILES = [*t0.FILES,Path(__file__).resolve()]
NAMES = ('trials.csv','dates.csv','branches.csv')
TOL = 1.e-10


def designs(depths=None):
    return product(b.P['timings'],b.P['positions'],depths or b.P['depths'])


def tag(ix,mode,d):
    return f'i{ix}_{mode}_d{d}'


def close(a,y,tol=TOL):
    np.testing.assert_allclose(a,y,atol=tol,rtol=0.)


def collect(t,controls,target):
    """Reconcile opening, allocation and child cover. Keep levels under local custody."""
    layer = target['layer']
    x = b.states(t,controls[:layer+2])
    m = t.m
    alloc = [t.allocation(a,u) for a,u in zip(x,controls)]
    opening = m.c0.q*target['opening']
    loss = m.p.inventory_survival
    close(t.s[18]+m.e*t.s[19]/loss,opening)
    last = np.array([opening])
    for z in alloc:
        last = np.repeat(last,len(z['q'])//len(last))
        close(z['physical'],z['inv']+z['earmarked']+z['client'])
        close(z['physical_delivery'],z['ds']+z['due'])
        close(z['physical'],loss*last+z['q']-z['physical_delivery'],1.e-8)
        require(min(z['q'].min(),z['physical'].min(),z['planned'].min())>0 and
                z['inv'].min()>=-b.K['raw'],'Physical stocks and plan')
        last = z['physical']
    root,parent,child = alloc[0],alloc[layer],alloc[layer+1]
    first = dict(opening=target['opening'],assigned=(opening-t.s[18])/m.c0.q,
                 root_total=root['physical'][0]/m.c0.q,root_free=root['inv'][0]/m.c0.q,
                 root_cover=root['physical'][0]/root['q'][0],root_q=root['q'][0]/m.c0.q,
                 root_delivered=root['physical_delivery'][0]/m.c0.q,
                 initial_order=t.s[5],root_spot=root['spot'][0],root_future=root['forward'][0])
    stats = []
    for n in range(len(child['spot'])):
        i,k = divmod(n,8)
        row = dict(parent=i,branch=k)
        for desc,which,j in [('p',parent,i),('c',child,n)]:
            for key in ('spot','q','forward','planned','physical','inv','earmarked','client',
                        'ds','due','physical_delivery'):
                row[desc+'_'+key] = float(which[key][j])
        stats.append(row)
    require(len(stats)==8**(layer+1),'Each compressed branch')
    return first,stats


def inspect(t,folder,data,version):
    index = folder/'index.json'
    attempts,ledger,outcomes,branches = [],[],{},[]
    start = b.inventory_anchor(t)
    def trial(name,cover,offset,source):
        path = folder/name
        item,v = b.read_trial(t,path,cover,offset,source,recheck=version=='B')
        passed = item['passed']
        stamp = digest(path/'audit.json')
        attempts.append(dict(path=name,audit=stamp,passed=passed,artifact=item.get('artifact'),
                             previous=source))
        scan = item.get('scan',{})
        reason = 'ok' if passed else (item.get('error') or ('conditions' if scan.get('failed')
                                 else 'economic' if scan.get('bad') else 'controls'))
        ledger.append(dict(trial=name,cover=cover,variation=offset,audit=stamp,passed=int(passed),
                          reason=reason,no_scan=int('scan' not in item),iterations=max(0,len(item['trace'])-1),
                          limit=item['trace'][-1]['limit'] if item['trace'] else None,
                          raw=scan.get('raw'),scaled=scan.get('scaled'),initial=scan.get('initial'),
                          margin=scan.get('minimum'),branches=scan.get('branches'),
                          artifact=item.get('artifact'),previous=source))
        if passed:
            require(v is not None and not scan['failed'] and not scan['bad'] and
                    b.s.d.accepted(scan,item['trace'][-1]['limit']) and
                    scan['branches']==16*(8**t.depth-1)//7 and
                    all(not (u['over'] or u['nonpositive']) for u in item['margins']),
                    'Same accepted trial')
            date = name.split('/')[0]
            if date in data and cover==data[date]['opening'] and offset in b.P['offsets']:
                outcomes[name] = collect(t,v,data[date])
            return item['artifact']
        return None

    replayed = t0.replay(data,start,t.origin,trial)
    expected = dict(sha256_lf=t.names,ix=t.ix,mode=t.mode,depth=t.depth,origin=t.origin,
                    attempts=attempts,calendar=replayed,policy=t.artifact)
    require(read(index)==expected,'Exact step sequence')
    names = [a['path'] for a in attempts]
    require(len(set(names))==len(names) and
            set(folder.rglob('audit.json'))=={folder/name/'audit.json' for name in names} and
            set(folder.rglob('solution.npz'))==
            {folder/a['path']/'solution.npz' for a in attempts if a['artifact']},'No untracked decisions')
    accepted = {n for a in replayed.values() for n in a['keep'].values()}
    require(set(outcomes)==accepted,'Selected roots')
    dates = []
    for date,target in data.items():
        keep = replayed[date]['keep']
        for shift in b.P['offsets']:
            name = keep.get(str(shift))
            status = 'accepted' if name else ('failed' if shift==0 or '0' in keep else 'blocked')
            which = dict(date=date,shift=shift)
            meta = dict(**which,status=status,trial=name,layer=target['layer'],balance=target['month'])
            if name:
                row,detail = outcomes[name]
                branches.extend(dict(**which,**r) for r in detail)
            else:
                row = {}
            dates.append((meta,row))
    keys = next(iter(outcomes.values()))[0].keys() if outcomes else []
    calendar = [dict(**meta,**{k:row.get(k) for k in keys}) for meta,row in dates]
    require(branches,'All targets failed: inspect full trial archive')
    return ledger,calendar,branches


def summary(scope,ix,mode,d,folder,tables):
    trials,dates,branches = tables
    solved = [r for r in trials if int(r['passed'])]
    peaks = {key:max(float(r[key]) for r in solved) for key in ('raw','scaled','initial')}
    return dict(scope=scope,ix=ix,mode=mode,depth=d,name=tag(ix,mode,d),
                index=digest(folder/'index.json'),trials=len(trials),checked=len(solved),
                no_scan=sum(int(r['no_scan']) for r in trials),
                witness_no_scan=sum(int(r['no_scan']) for r in trials if r['artifact']),
                all_branches=sum(int(r['branches']) for r in solved),
                over_internal=sum(float(r['limit'])>b.K['internal'] for r in solved),
                limit=max(float(r['limit']) for r in solved),
                trials_by_reason=dict(Counter(r['reason'] for r in trials)),
                max_steps=max(int(r['iterations']) for r in trials),
                peaks=peaks,min_room=min(float(r['margin']) for r in solved),
                targets=len(dates),status=dict(Counter(r['status'] for r in dates)),
                solved_by_offset=[sum(int(r['shift'])==k and r['status']=='accepted'
                                    for r in dates) for k in b.P['offsets']],
                distinct=len({r['date'] for r in dates if r['status']=='accepted'}),
                scored_branches=len(branches))


def validate_case(r):
    f = SOURCES[r['scope']]
    ix,m,d = r['ix'],r['mode'],r['depth']
    y = r['solved_by_offset']
    n = r['status'].get('accepted',0)
    require((ix,m,d) in designs() and r['name']==tag(ix,m,d) and
            0<r['distinct']==y[0]<=len(f.DATES) and 0<=min(y)<=max(y)==y[0] and
            sum(y)==n and sum(r['status'].values())==r['targets']==3*len(f.DATES) and
            r['status'].get('blocked',0)==2*(len(f.DATES)-y[0]) and
            8*n<=r['scored_branches']<=8*n+(0 if f is t0 else 56*3) and
            r['trials_by_reason']['ok']==r['checked'] and r['trials']==sum(r['trials_by_reason'].values())
            and 0<=r['over_internal']<=r['checked'] and 0<=r['limit']<=b.K['normalized']
            and 0<=r['witness_no_scan']<=r['no_scan']<=r['trials']-r['checked']
            and r['checked']>=n+1 and r['all_branches']==r['checked']*16*(8**d-1)//7 and
            0<r['min_room'] and 0<=r['peaks']['raw']<=b.K['raw'] and
            0<=r['peaks']['scaled']<=b.K['normalized'] and
            0<=r['peaks']['initial']<=b.K['state'] and len(r['index'])==64 and
            set(r['local_sha256'])==set(NAMES) and all(len(h)==64 for h in r['local_sha256'].values()),
            'Aligned receipts')
    return r


def position(t):
    h = hashlib.sha256(t.mode.encode('ascii'))
    for x in [t.h,t.policy,t.center,t.var,t.volume if t.mode=='near' else 0.]:
        a = np.asarray(x,dtype='<f8')
        require(np.isfinite(a).all(),'Finite policy')
        h.update(str(a.shape).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()


def build(study,version,archive,dest,scope,ix,mode,depth):
    f = SOURCES[scope]
    data = f.vintages(study,version)
    require(data==f.vintages(study,'A' if version=='B' else 'B'),'Same input vintage')
    t,u = f.construct(study,version,ix,mode,depth)
    del u
    folder = b.group(archive,ix,mode,depth)
    tables = inspect(t,folder,data,version)
    sig = summary(scope,ix,mode,depth,folder,tables)
    sig['sha256_lf'] = fingerprints(FILES)
    path = private_directory(b.group(dest,ix,mode,depth))
    result = finish(path,sig,dict(zip(NAMES,tables,strict=True)))
    validate_case(result)
    write_json(path/'replica.json',dict(version=version,recheck=version=='B',
               actual_rule=position(t),timing_source=t.artifact,origin=t.origin,
               certificate=digest(path/'audit.json')))
    print('verified',version,scope,result['name'],result['status'],result['peaks'],flush=True)


def record(dir1,archive,ix,mode,d):
    p = b.group(dir1,ix,mode,d)
    r = read(p/'audit.json')
    check_hashes(r,FILES)
    validate_case(r)
    folder = b.group(archive,ix,mode,d)
    tables = [rows(p/key,r['local_sha256'][key]) for key in NAMES]
    require(r==dict(**summary(r['scope'],ix,mode,d,folder,tables),sha256_lf=r['sha256_lf'],
                    local_sha256=r['local_sha256']),'Balances and saved receipts')
    return r,tables


def replicas(dest,other,key):
    require(dest.resolve()!=other.resolve(),'Independent paths')
    stamps,settings = [],[]
    for v,dir1 in [('A',dest),('B',other)]:
        sub = b.group(dir1,*key)
        doc = read(sub/'replica.json')
        require(doc['version']==v and doc['recheck']==(v=='B') and
                doc['certificate']==digest(sub/'audit.json'),'Fresh rebuild and independent residual scan')
        stamps.append(digest(sub/'replica.json'))
        settings.append({k:doc[k] for k in ('actual_rule','timing_source','origin')})
    require(stamps[0]!=stamps[1] and settings[0]==settings[1],'Two replicas, identical rules')
    return dict(**settings[0],receipts=stamps)


def validate(scope,r=None):
    source = SOURCES[scope]
    if r is None:
        r = read(source.OUT)
    check_hashes(r,FILES)
    require(r['id']==source.P['id'] and r['scope']==scope and
            [a['name'] for a in r['cases']]==[tag(*g) for g in designs()],'All designs')
    rules = r['rules']
    require(list(rules)==[q['name'] for q in r['cases']] and
            len({q['actual_rule'] for q in rules.values()})==4,'Four actual position rules')
    for case in r['cases']:
        a = rules[case['name']]
        require(a['actual_rule']==rules[tag(case['ix'],case['mode'],5)]['actual_rule'] and
                len(set(a['receipts']))==2 and all(len(bytes.fromhex(h))==32 for h in
                [*a['receipts'],a['timing_source'],a['origin'],a['actual_rule']]),'Policy identities')
        require(validate_case(case)['scope']==scope and 'sha256_lf' not in case,'Same run')
    require(r['totals']=={key:sum(u[key] for u in r['cases'])
                           for key in ('trials','checked','all_branches','targets','scored_branches')}
            and r['accepted']==sum(u['status']['accepted'] for u in r['cases']),'Coverage')
    return r


def certify(scope,archive,dest,other,public=False):
    f = SOURCES[scope]
    expected = []
    for key in designs():
        left,_ = record(dest,archive,*key)
        right,_ = record(other,archive,*key)
        require(left==right,'Second path differs')
        expected.append({k:v for k,v in left.items() if k!='sha256_lf'})
    result = validate(scope,dict(id=f.P['id'],scope=scope,cases=expected,sha256_lf=fingerprints(FILES),
             rules={tag(*k):replicas(dest,other,k) for k in designs()},
             totals={k:sum(r[k] for r in expected) for k in
                     ('trials','checked','all_branches','targets','scored_branches')},
             accepted=sum(r['status']['accepted'] for r in expected)))
    if public:
        write_json(f.OUT,result)
    require(result==validate(scope),'Published result')
    print(scope,result['totals'],result['accepted'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scope',choices=SOURCES,required=True)
    p.add_argument('--study',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--other',type=Path)
    p.add_argument('--version',choices=('A','B'))
    p.add_argument('--ix',type=int)
    p.add_argument('--mode')
    p.add_argument('--depth',type=int)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.other:
        certify(a.scope,a.archive,a.dest,a.other,a.public)
    elif a.study:
        require(not a.public,'Compare first')
        build(a.study,a.version,a.archive,a.dest,a.scope,a.ix,a.mode,a.depth)
    else:
        print(validate(a.scope)['totals'])
