"""#577. What changes if a capped worker solve has one extra iteration block?"""
import argparse
import json
from pathlib import Path

from . import delivery_worker_report as report
from .record import ROOT, require, digest, read, write_json, fingerprints, check_hashes
from .delivery_history_release import validate_counts

w = report.src
REG = ROOT/'references/lc_evidence_delivery_worker_extension_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_extension_20261226.json'
FILES = list(dict.fromkeys([*report.FILES,REG,Path(__file__).resolve()]))


def eligible(a):
    return (not a['preserved'] and 'failure' not in a and a['limit']>w.RAW and
            len(a['trace'])==19 and a['trace'][-1]['limit']==a['limit'])


def resolved(a,b):
    if 'failure' in a or a['limit']>w.RAW:
        return 'numerical'
    if b['passed']:
        return 'accepted'
    return 'other_checks'


def folders(base,i,m,lane):
    return tuple(w.src.path(base/name,i,m,lane) for name in ('开盘扰动558','工人制约575','迭代续查577'))


def batches(base,i,m,lane,action):
    """Can start after one #575 lane is complete. Publish only after both audits."""
    require(not base.resolve().is_relative_to(ROOT),'Private archive')
    previous,worker,dest = folders(base,i,m,lane)
    a = read(worker/'index.json')
    entries = a['items']
    check_hashes(a,w.FILES)
    require(a['id']==575 and a['lane']==lane and
            [(z['day'],z['pair']) for z in entries]==w.pairs(lane),'Whole signed lane')
    source = None
    results = []
    proof = fingerprints(FILES)
    for z in entries:
        d,k = z['day'],z['pair']
        path = worker/d/f'pair{k}'
        rec = read(path/'audit.json')
        require(digest(path/'audit.json')==z['receipt'] and z['preserved']==rec['preserved'],
                'Stage one unchanged')
        if not eligible(rec):
            continue
        if source is None:
            t,source,stamp,_,_ = w.src.prepare(base,i,m,'B' if action=='verify' else 'A')
            require(stamp==a['history'],'Shared original data and history')
        key,x,v = source(d,k)
        old = previous/d/f'pair{k}'
        original,first = w.src.load(t,old,key,False)
        _,(X,V) = w.load(t,path,key,w.key_for(key,original,old),first,True)
        sub = dest/d/f'pair{k}'
        meta = dict(original=z['receipt'],day=d,sign=key['sign'],preserved=False,seed=None)
        if action=='run' and not (sub/'audit.json').exists():
            w.compute(t,sub,old,key,V,meta,None)
        ext,y = w.load(t,sub,key,meta,None,True)
        require(ext['trace'] and ext['trace'][0]['limit']==rec['limit'],'Start from frozen last iterate')
        results.append(dict(day=d,pair=k,receipt=digest(sub/'audit.json')))
        if action=='verify':
            audit = w.review(t,key,ext,y)
            if not (sub/'check.json').exists():
                write_json(sub/'check.json',audit)
            require(read(sub/'check.json')==audit,'Independent worker check')
        print('checked',action,i,m,lane,d,k,flush=True)
    require(proof==fingerprints(FILES),'Stable projection code')
    seal = dict(id=577,sha256_lf=proof,source=digest(worker/'index.json'),items=results)
    if action=='run' and not (dest/'index.json').exists():
        write_json(dest/'index.json',seal)
    require(read(dest/'index.json')==seal,'Complete numerical continuation')
    if action=='verify':
        stamp = dict(first=digest(dest/'index.json'),checks=[
            digest(dest/r['day']/('pair'+str(r['pair']))/'check.json') for r in results])
        if not (dest/'review.json').exists():
            write_json(dest/'review.json',stamp)
        require(read(dest/'review.json')==stamp,'Exact accepted and rejected checks')


def summarize(rows):
    require(len(rows)==176,'Every target pair')
    names = ('accepted','numerical','other_checks')
    old = {key:0 for key in names}
    added = old.copy()
    new = old.copy()
    changed = []
    for prior,ext in rows:
        old[resolved(*prior)] += 1
        require(eligible(prior[0])==(ext is not None),'All and only capped cases')
        if ext is not None:
            added[resolved(*ext)] += 1
            if ext[1]['passed']:
                changed.append(ext)
        new[resolved(*(ext or prior))] += 1
    scans = [z['scan'] for _,b in changed for z in b['checks']]
    return dict(original=old,extension=added,combined=new,checked_branches=sum(s['branches'] for s in scans),
                peaks={k:max((s[k] for s in scans),default=None) for k in ('raw','scaled','initial')})


def evidence(base,i,m):
    rows = []
    for lane in (0,1):
        previous,worker,dest = folders(base,i,m,lane)
        stamp = read(previous/'index.json')
        check_hashes(stamp,w.src.FILES)
        require(read(previous/'review.json')==dict(first=digest(previous/'index.json'),edition='B',
                accepted=sum(v['passed'] for v in stamp['items'])),'Original edition B')
        history = {k:v for k,v in stamp.items() if k not in ('lane','items')}
        require((history['id'],history['ix'],history['mode'])==(558,i,m) and
                [(z['day'],z['pair']) for z in stamp['items']]==w.pairs(lane),'Same earlier design')
        stages = report.certify(worker,history,lane)
        index = read(dest/'index.json')
        check_hashes(index,FILES)
        seal = read(dest/'review.json')
        require(index['source']==digest(worker/'index.json') and seal['first']==digest(dest/'index.json'),
                'Signed extension')
        extra = iter(zip(index['items'],seal['checks'],strict=True))
        for z in stamp['items']:
            d,k = z['day'],z['pair']
            a,b = stages[d,k]
            folder = worker/d/f'pair{k}'
            rec,check = read(folder/'audit.json'),read(folder/'check.json')
            require(digest(folder/'audit.json')==a['receipt'] and digest(folder/'check.json')==b['receipt']
                    and rec['original']==z['receipt'] and rec['preserved']==z['passed']
                    and w.accepted(rec,check['checks'])==b['passed']==check['passed'],'Original verification')
            ext = None
            if eligible(rec):
                r,h = next(extra)
                sub = dest/d/f'pair{k}'
                x,y = read(sub/'audit.json'),read(sub/'check.json')
                require(r==dict(day=d,pair=k,receipt=digest(sub/'audit.json')) and
                        h==digest(sub/'check.json') and x['original']==a['receipt'] and
                        w.accepted(x,y['checks'])==y['passed'],'Exact same rejected initial candidate')
                ext = x,y
            rows.append(((rec,check),ext))
        require(next(extra,None) is None,'No supplementary trials outside the ledger')
    return summarize(rows)


def portable(q):
    check_hashes(q,FILES)
    require(set(q)=={'id','groups','sha256_lf'} and q['id']==read(REG)['id']==577 and
            set(q['groups'])=={f'i{i}_{m}' for i,m in report.RULES},'Registered rules only')
    for a in q['groups'].values():
        require(set(a)=={'original','extension','combined','peaks','checked_branches'},'No other results')
        validate_counts({k:v for k,v in a.items() if k!='peaks'})
        old,added,new = [a[k] for k in ('original','extension','combined')]
        require(set(old)==set(new)==set(added)=={'accepted','numerical','other_checks'} and
                sum(old.values())==sum(new.values())==176 and sum(added.values())<=old['numerical'] and
                all(new[k]==old[k]+added[k] for k in ('accepted','other_checks')) and
                a['checked_branches']==added['accepted']*18720,'Reconcile both ledgers')
        require(set(a['peaks'])=={'raw','scaled','initial'},'Certified tolerances')
        for k,x in a['peaks'].items():
            require((type(x) in (int,float) and 0<=x<=w.src.verify.ck.threshold(k))
                    if added['accepted'] else x is None,'No tolerance change')


def release(base):
    q = dict(id=577,sha256_lf=fingerprints(FILES),
             groups={f'i{i}_{m}':evidence(base,i,m) for i,m in report.RULES})
    portable(q)
    return q


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--ix',type=int,choices=(1,3))
    cli.add_argument('--mode',choices=('free','near'))
    cli.add_argument('--lane',type=int,choices=(0,1))
    cli.add_argument('--action',choices=('run','verify'))
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    if args.action:
        require(args.base and not args.check and None not in (args.lane,args.ix,args.mode),'Explicit lane')
        batches(args.base,args.ix,args.mode,args.lane,args.action)
    else:
        require(args.base or args.check,'Licensed input or portable check required')
        item = release(args.base) if args.base else read(PUBLIC)
        portable(item)
        if args.check:
            require(item==read(PUBLIC),'Unchanged cap sensitivity')
            print('Verified #577','authorized' if args.base else 'portable')
        else:
            print(json.dumps(item,indent=2,allow_nan=False))
